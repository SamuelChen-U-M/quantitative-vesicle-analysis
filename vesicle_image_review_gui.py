"""Step 5 image-first review with field-wide decisions and single-object edits."""
from collections import defaultdict
from pathlib import Path
import json
import copy
import numpy as np
from PyQt6.QtCore import Qt, QThread, pyqtSignal, pyqtSlot, QObject, QRunnable, QThreadPool
from PyQt6.QtGui import QKeySequence,QShortcut
from PyQt6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QPushButton,QLabel,QComboBox,QCheckBox,
    QMenu,QFileDialog,QMessageBox,QApplication,QScrollArea)
from vesicle_review_canvas import FieldCanvas,MARKS
from vesicle_field_review import status,geometry_directory,recheck,suggestion_candidate
from vesicle_review_session import next_revision,finite,unreviewed_flags, included, placement_remeasurement_needed
from vesicle_review_queue_gui import METRICS,REASONS,PublishWorker
from vesicle_review import ReviewGeometry,overlay_regions,boundary
from vesicle_review_draft import stage_object,restore_overlay,override_file
from vesicle_region_preview import build_preview
from vesicle_io import find_signal_for_mask,load_mask


class ObjectMenu(QMenu):
    def keyPressEvent(self,event):
        key=event.text().upper()
        for a in self.actions():
            if key and key==a.data() and not event.modifiers() and a.isEnabled():
                self.setActiveAction(a);self.close();a.trigger();return
        super().keyPressEvent(event)


class RecoveryWorker(QThread):
    result=pyqtSignal(bool,str)
    def __init__(self,args,parent):
        super().__init__(parent);self.args=args
    def run(self):
        from vesicle_review_session import recover_review
        try:self.result.emit(True,recover_review(*self.args))
        except Exception as exc:self.result.emit(False,str(exc))


class PreviewSignals(QObject):
    completed = pyqtSignal(object)


class RegionPreviewTask(QRunnable):
    def __init__(self,ticket,args):
        super().__init__();self.ticket=ticket;self.args=args;self.signals=PreviewSignals()
    def run(self):
        try:result=(self.ticket,build_preview(**self.args),'')
        except Exception as exc:result=(self.ticket,None,str(exc))
        self.signals.completed.emit(result)


class ImageReview(QWidget):
    def __init__(self,tab):
        super().__init__();self.tab=tab;self.session=None;self.groups={};self.key=None;self.edit_id=None
        self.geometry=None;self.signal=None;self.order=[];self.at=0;self.loading=False
        self._label_source=None
        self._preview_ticket=0;self._preview_job=None;self._preview_request=None;self._preview_layers=None
        layout=QVBoxLayout(self)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground,True)
        self.setStyleSheet("""QWidget#imageReview,QWidget#reviewSide,QScrollArea{background:palette(base);} QLabel#heading{font-size:19px;font-weight:600;}
        QLabel#sectionTitle{font-weight:600;padding-top:8px;border-top:1px solid #aebbc7;}
        QPushButton,QComboBox{background:palette(base);color:palette(text);border:1px solid #aab6c2;border-radius:4px;padding:5px 9px;}
        QPushButton:disabled{color:palette(mid);} QPushButton:hover:enabled{background:palette(alternate-base);}
        QPushButton#primary{color:white;background:#19639a;border:0;border-radius:4px;font-weight:600;}
        QPushButton#primary:disabled{background:#849cae;} QLabel#secondary{color:palette(text);}""")
        self.setObjectName('imageReview')
        header=QHBoxLayout();layout.addLayout(header)
        title_box=QVBoxLayout();header.addLayout(title_box,1)
        self.heading=QLabel('Review images');self.heading.setObjectName('heading');title_box.addWidget(self.heading)
        self.subtitle=self.label(title_box)
        self.open=self.button(header,'Open Results…',tab.open_review_results)
        self.advanced=self.button(header,'Advanced review',lambda:tab.review_pages.setCurrentIndex(1))
        body=QHBoxLayout();layout.addLayout(body,1)
        left=QVBoxLayout();body.addLayout(left,3)
        self.display_controls=QWidget();controls=QHBoxLayout(self.display_controls);controls.setContentsMargins(0,0,0,0)
        self.label_mode=QComboBox();self.label_mode.setAccessibleName('Object labels')
        for caption,value in [('Selected only','selected'),('All outside','outside'),('Hide all','hidden'),('Centered (current)','centered')]:
            self.label_mode.addItem(caption,value)
        self.label_mode.setCurrentIndex(self.label_mode.findData('centered'))
        self.label_mode.setToolTip('Outside labels point to the object without covering it. If a label cannot fit safely, use the Object list.')
        self.label_size=QComboBox();self.label_size.setAccessibleName('Label size')
        self.label_size.addItem('Small','small');self.label_size.addItem('Standard','standard')
        for caption,combo in [('Object labels',self.label_mode),('Size',self.label_size)]:
            label=QLabel(caption);label.setBuddy(combo);controls.addWidget(label);controls.addWidget(combo)
        self.label_note=QLabel();self.label_note.setToolTip('These IDs are available in the Object list: no label and leader fit without covering another object.')
        controls.addWidget(self.label_note);controls.addStretch();left.addWidget(self.display_controls)
        self.canvas=FieldCanvas();left.addWidget(self.canvas,1)
        self.legend=QLabel('Orange · surface band     Violet · local background     Red · aggregate');self.legend.setWordWrap(True);left.addWidget(self.legend)
        self.object_bar=QWidget();bar=QHBoxLayout(self.object_bar);bar.setContentsMargins(0,0,0,0)
        self.objects=QComboBox();self.objects.setAccessibleName('Selected object and review status')
        self.objects.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        name=QLabel('Object');name.setBuddy(self.objects);bar.addWidget(name);bar.addWidget(self.objects,1)
        self.actions=self.button(bar,'Object actions…',self.open_object_actions)
        self.actions.setToolTip('Change (C), validate (V), or exclude (X) the selected object. You can also right-click an object.')
        left.addWidget(self.object_bar)
        scroller=QScrollArea();scroller.setWidgetResizable(True);scroller.setFrameShape(QScrollArea.Shape.NoFrame)
        body.addWidget(scroller,2);side=QWidget();side.setObjectName('reviewSide');scroller.setWidget(side);col=QVBoxLayout(side)
        self.filter=QComboBox();self.filter.addItems(['Images with issues','All images']);col.addWidget(self.filter)
        self.metric=QComboBox();col.addWidget(self.metric)
        row=QHBoxLayout();col.addLayout(row)
        self.counter=QLabel('');row.addWidget(self.counter,1)
        self.prev=self.button(row,'‹',lambda:self.navigate(-1));self.next=self.button(row,'›',lambda:self.navigate(1))
        self.filename=self.label(col);self.shift_title=self.label(col);self.shift_title.setText('Field alignment');self.shift_title.setObjectName('sectionTitle')
        self.shift=self.label(col)
        self.align=self.button(col,'Inspect field alignment…',self.inspect_alignment)
        self.issue_title=self.label(col);self.issue_title.setText('Objects needing attention');self.issue_title.setObjectName('sectionTitle');self.detail=self.label(col)
        from vesicle_review_canvas import COLORS
        chips = []
        for k, name in (('ready','Ready'),('excluded','Excluded'),('warning','Warning'),('failed','Failed'),
                        ('included','Validated'),('accepted','Accepted'),('pending','Pending')):
            ink = '#172a3b' if k in ('ready','warning') else 'white'
            chips.append(f'<span style="background-color:{COLORS[k]};color:{ink};">&nbsp;{MARKS[k]}{name}&nbsp;</span>')
        self.status_key = self.label(col)
        self.status_key.setText(' '.join(chips))
        self.objects.activated.connect(self.choose_from_list)
        self.raw=QCheckBox('Raw fluorescence');col.addWidget(self.raw)
        self.editor=QWidget();edit=QVBoxLayout(self.editor);edit.setContentsMargins(0,0,0,0);col.addWidget(self.editor)
        self.tool=QComboBox()
        for name,value in [('Outline','outline'),('Exclude background pixels','add'),('Restore background eligibility','remove')]:self.tool.addItem(name,value)
        edit.addWidget(self.tool);self.edit_help=self.label(edit)
        self.reach=QWidget();reach_row=QHBoxLayout(self.reach);reach_row.setContentsMargins(0,0,0,0);reach_row.addWidget(QLabel('Edge reach'))
        self.reach_buttons={}
        for name,value in [('Local',.08),('Medium',.16),('Wide',.24)]:
            b=self.button(reach_row,name,lambda v=value:self.set_reach(v));b.setCheckable(True)
            b.setStyleSheet('QPushButton:checked {background:#19639a;color:white;}')
            b.setChecked(value==.24);self.reach_buttons[value]=b
        edit.addWidget(self.reach)
        self.undo_drag=self.button(edit,'Undo drag',self.canvas.undo_drag)
        self.reinstate=QCheckBox('Validate this object after saving');self.reinstate.setChecked(True)
        self.reinstate.setToolTip('Validates every available metric for this object in this channel. Uses the geometry you reviewed. Uncheck to keep the current review choice.')
        edit.addWidget(self.reinstate)
        self.save_btn=self.button(edit,'Save',self.save_edit,True)
        self.save_btn.setToolTip('Enter: save the edit with the selected validation choice. Measurements update when you publish the reviewed run.')
        self.recheck_btn=self.button(edit,'Save && recheck (optional)',lambda:self.save_edit(check=True))
        self.recheck_btn.setToolTip('Remeasure this image now to inspect updated values and QC. This can take several seconds.')
        self.back=self.button(edit,'Back to image',self.back_to_image)
        self.qc_next=self.button(col,'Apply QC decisions && next',self.approve)
        self.qc_next.setToolTip('Original action: accept eligible warnings for this metric and exclude remaining failures. Keep prior validations and exclusions.')
        self.accept=self.button(col,'Validate remaining && next  (Enter)',lambda:self.approve(validate=True),True)
        self.accept.setToolTip('Validate all objects in this image and channel, including QC failures, except objects already marked Exclude.')
        self.impact=self.label(col);col.addStretch()
        foot=QHBoxLayout();layout.addLayout(foot);self.message=self.label(foot);foot.setStretch(0,1)
        self.undo=self.button(foot,'Undo decision',self.undo_decision)
        self.publish=self.button(foot,'Publish reviewed run',self.publish_run)
        self.retry=self.button(foot,'Recover staged run…',lambda:self.publish_run(recover=True))
        self.plot=self.button(foot,'Continue to plotting →',self.continue_plot)
        for button, color in ((self.publish, '#26734e'), (self.plot, '#1769a2')):
            button.setStyleSheet('QPushButton:enabled {background-color: '+color+';color:white;font-weight:bold;padding:5px 12px;} QPushButton:disabled {color:#68747b;background:#e6eaed;}')
        self.raw.toggled.connect(self.paint_image);self.filter.currentIndexChanged.connect(self.reset_filter)
        self.metric.currentIndexChanged.connect(self.change_metric);self.tool.currentIndexChanged.connect(self.tool_changed)
        self.tab.metric_combo.currentIndexChanged.connect(self.sync_metric)
        self.label_mode.currentIndexChanged.connect(self.update_label_display)
        self.label_size.currentIndexChanged.connect(self.update_label_display)
        self.canvas.objectClicked.connect(self.pick_object);self.canvas.actionsRequested.connect(self.menu)
        self.canvas.labelsInListOnly.connect(lambda count:self.label_note.setText(f'{count} in list only' if count else ''),
                                             Qt.ConnectionType.QueuedConnection)
        self.canvas.changed.connect(self.edit_buttons);self.canvas.notice.connect(self.message.setText)
        self.canvas.shortcut.connect(self.object_shortcut)
        self.shortcut=QShortcut(QKeySequence.StandardKey.Undo,self);self.shortcut.activated.connect(self.undo_action)
        for key in (Qt.Key.Key_Return,Qt.Key.Key_Enter):
            shortcut=QShortcut(QKeySequence(key),self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(self.enter_action)
        self.clear()

    def sync_metric(self,*unused):
        if self.loading or not self.session:return
        i=self.metric.findData(self.tab.metric_combo.currentData())
        if i>=0 and i!=self.metric.currentIndex():self.metric.setCurrentIndex(i)

    def button(self,layout,name,callback,primary=False):
        b=QPushButton(name)
        if primary:b.setObjectName('primary')
        b.clicked.connect(lambda:callback());layout.addWidget(b);return b
    def label(self,layout):
        label=QLabel();label.setWordWrap(True);layout.addWidget(label);return label

    def clear(self):
        self.invalidate_band_preview()
        self.session=None;self.key=None;self.groups={};self.order=[];self.geometry=None;self.signal=None;self.edit_id=None
        self.canvas.finish();self.canvas.image=None;self.canvas.selected=None;self.canvas.update()
        self.object_bar.hide();self.display_controls.hide();self.actions.setEnabled(False);self.legend.clear()
        self.editor.hide();self.message.setText('Open a completed Results folder to review its images.')
        for w in (self.prev,self.next,self.align,self.objects,self.accept,self.qc_next,self.undo,self.publish,self.retry,self.plot):w.setEnabled(False)
        for w in (self.filename,self.shift,self.detail,self.impact,self.counter):w.clear()
        self.objects.clear()

    def bind(self,rows):
        self.clear();self.session=self.tab.review_queue.session
        if self.session is None:
            problem=self.tab.review_queue.summary.text()
            self.message.setText(problem or 'For older CSVs without a published run manifest, use Advanced review.');return
        self.loading=True;self.groups=defaultdict(list)
        for row in rows:self.groups[(row['mask_file'],row.get('signal_channel',''))].append(row)
        source=Path(self.session.directory).resolve()
        if source!=self._label_source:
            self._label_source=source
            kind=(self.tab.review_settings or {}).get('object_type')
            if not kind:
                types={r.get('object_type') for group in self.groups.values() for r in group if r.get('object_type')}
                kind=next(iter(types)) if len(types)==1 else None
            self.label_mode.setCurrentIndex(self.label_mode.findData('selected' if kind=='super' else 'centered'))
            self.label_size.setCurrentIndex(0)
        self.update_label_display()
        self.metric.clear()
        for i in range(self.tab.metric_combo.count()):
            name=self.tab.metric_combo.itemData(i);self.metric.addItem(METRICS.get(name,name.replace('_',' ')),name)
        self.metric.setCurrentIndex(self.tab.metric_combo.currentIndex())
        self.loading=False;self.message.setText('Click an object to inspect it. Right-click for Change, Validate or Exclude.')
        # Historical runs store an unused candidate transform. Recheck qualifying fields first.
        # Resume an existing draft exactly as saved, including a v6.2 draft
        # that may have a matching retained publication ready for recovery.
        if (self.tab.review_settings or {}).get('object_type')=='bead' and not self.session.dirty:
            self.upgrade_suggestions()
        self.reset_filter()

    def upgrade_suggestions(self):
        failures=[]
        for key,rows in self.groups.items():
            artifact=rows[0].get('correction_artifact')
            if not artifact or artifact in self.session.data['pending'] or rows[0].get('alignment_status')!='alignment_unverified':continue
            try:
                data=json.loads((self.session.directory/'Corrections'/artifact).read_text(encoding='utf-8'))
                if suggestion_candidate(data,self.tab.review_settings):
                    recheck(self.session,rows,self.tab.mask_dir_edit.text(),self.tab.signal_dir_edit.text(),{'assess_suggestion':True})
            except (ValueError,OSError,KeyError) as exc:failures.append(f'{key[0]}: {exc}')
        if failures:self.message.setText('Automatic shift held for review. '+failures[0])

    def change_metric(self):
        if self.loading or not self.session:return
        i=self.tab.metric_combo.findData(self.metric.currentData())
        if i>=0:self.tab.metric_combo.setCurrentIndex(i)
        self.reset_filter()

    def states(self,key):
        return {int(float(r['vesicle_id'])):status(self.session.effective(r),self.metric.currentData() or '') for r in self.groups[key]}

    def reset_filter(self,*unused,prefer=None):
        if self.loading or not self.session:return
        self.order=sorted(k for k in self.groups if self.filter.currentIndex() or
                          any(v in ('warning','failed','pending') for v in self.states(k).values()) or
                          any(included(self.session.effective(r)) and not finite(self.session.effective(r),self.metric.currentData() or '')
                              for r in self.groups[k]))
        self.at=self.order.index(prefer) if prefer in self.order else min(self.at,max(0,len(self.order)-1))
        self.show_field()

    def show_field(self):
        self.invalidate_band_preview()
        if self.message.text().startswith('Could not verify this field:'):
            self.message.clear()
        self.key=self.order[self.at] if self.order else None;self.geometry=None;self.signal=None
        self.edit_id=None;self.canvas.finish();self.canvas.selected=None;self.canvas.image=None;self.canvas.update()
        if self.key:
            try:
                name,channel=self.key;rows=self.groups[self.key]
                mask=Path(self.tab.mask_dir_edit.text())/Path(name.replace(chr(92),'/')).name
                signal_path=find_signal_for_mask(mask.name,dict(self.tab.channel_dirs)[channel])
                self.signal,_=self.tab._load_display_plane(signal_path,self.tab.review_settings)
                labels=load_mask(mask)
                if labels.shape!=self.signal.shape:raise ValueError('Signal and mask shapes differ.')
                self.mask_path,self.signal_path=mask,signal_path
                self.labels=labels
                if self.tab.review_settings:
                    values={int(float(r['vesicle_id'])):self.session.effective(r) for r in rows}
                    artifact=rows[0].get('correction_artifact')
                    self.geometry=ReviewGeometry(geometry_directory(self.session,artifact),mask,labels,self.signal,values,self.tab.review_settings)
                    restore_overlay(self.session,artifact,self.geometry)
                    # Verify measured regions before enabling review actions. layers()
                    # caches the result; deferred fields deliberately use new bands.
                    if not self.deferred_field():
                        self.geometry.layers()
                    self.labels=self.geometry.measured
            except Exception as exc:
                self.signal=None;self.geometry=None;self.labels=None;self.legend.clear()
                self.message.setText('Could not verify this field: '+str(exc))
        self.refresh()
        if self.deferred_field() and self.geometry and self.signal is not None:
            self.queue_band_preview()

    def invalidate_band_preview(self):
        self._preview_ticket+=1;self._preview_request=None;self._preview_layers=None

    def queue_band_preview(self):
        self.invalidate_band_preview()
        try:
            artifact=self.groups[self.key][0]['correction_artifact']
            overrides=json.loads(override_file(self.session,artifact).read_text())
            arrays=self.geometry.correction_arrays
            args=dict(signal=self.signal.copy(),labels=self.geometry.labels.copy(),measured=self.geometry.measured.copy(),
                      valid=arrays['valid'].copy(),add=arrays['manual_add'].copy(),remove=arrays['manual_remove'].copy(),
                      settings=copy.deepcopy(self.tab.review_settings),metadata=copy.deepcopy(self.geometry.correction_data),
                      overrides=overrides,display_ids=[int(r['vesicle_id']) for r in self.groups[self.key]])
            self._preview_request=(self._preview_ticket,args)
            self.start_band_preview()
        except Exception as exc:
            self.message.setText('Edit saved. Band preview unavailable: '+str(exc)+'. Measurements still update on publication.')

    def start_band_preview(self):
        if self._preview_job is not None or self._preview_request is None:return
        ticket,args=self._preview_request;self._preview_request=None
        job=RegionPreviewTask(ticket,args);self._preview_job=job
        job.signals.completed.connect(self.band_preview_finished,Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(job)

    @pyqtSlot(object)
    def band_preview_finished(self,result):
        self._preview_job=None
        ticket,layers,error=result
        if ticket==self._preview_ticket and self.deferred_field():
            self._preview_layers=layers
            self.paint_image()
            self.message.setText(('Edit saved. Band preview unavailable: '+error) if error else
                'Band preview updated with fresh aggregate detection. Measurements and QC remain pending publication.')
        self.start_band_preview()

    def deferred_field(self):
        return bool(self.session and self.key and self.session.data['pending'].get(
            self.groups[self.key][0].get('correction_artifact'),{}).get('deferred'))

    def refresh(self):
        editing=self.edit_id is not None;visible=self.key is not None;usable=visible and self.signal is not None
        self.heading.setText(f'Edit object {self.edit_id}' if editing else 'Review images')
        self.editor.setVisible(editing)
        self.display_controls.setVisible(usable and not editing)
        self.object_bar.setVisible(usable and not editing)
        self.actions.setEnabled(usable and not editing and self.canvas.selected is not None)
        for w in (self.filter,self.metric,self.align,self.objects,self.qc_next,self.accept,self.impact,self.shift_title,self.issue_title,self.shift,self.detail):w.setVisible(not editing)
        for w in (self.open,self.advanced,self.plot,self.retry):w.setEnabled(not editing and (self.session is not None or w in (self.open,self.advanced)))
        self.prev.setEnabled(not editing and self.at>0);self.next.setEnabled(not editing and self.at<len(self.order)-1)
        self.undo.setEnabled(not editing and bool(self.session and self.session.data['history']))
        self.publish.setEnabled(not editing and bool(self.session and self.session.dirty))
        self.plot.setEnabled(not editing and self.session is not None and not self.session.dirty)
        self.plot.setToolTip('Publish the reviewed run before plotting.' if self.session and self.session.dirty else 'Open these measurements in Step 6.')
        self.counter.setText(f'Image {self.at+1} of {len(self.order)}' if visible else 'No images in this view')
        if not visible:
            self.filename.clear();self.detail.setText('Select All images to revisit reviewed objects.')
            self.legend.clear()
            self.shift.clear();self.impact.clear();self.objects.clear();self.accept.setEnabled(False);self.qc_next.setEnabled(False);self.align.setEnabled(False);return
        rows=self.groups[self.key];states=self.states(self.key)
        self.filename.setText(rows[0]['image_file'])
        self.subtitle.setText((self.key[1] or 'Signal')+' · '+self.metric.currentText())
        self.objects.clear();self.objects.addItem('Inspect an object…',None)
        for n,kind in states.items():
            result=self.session.effective(self.row(n))
            suffix=' · publish to remeasure' if placement_remeasurement_needed(result) else (' · value missing' if kind=='included' and not finite(result,self.metric.currentData() or '') else '')
            self.objects.addItem(f"{MARKS[kind]}{n} · {'validated' if kind=='included' else kind}{suffix}",n)
        self.objects.setCurrentIndex(max(0,self.objects.findData(self.canvas.selected)))
        w=sum(v=='warning' for v in states.values());f=sum(v=='failed' for v in states.values())
        results=[self.session.effective(r) for r in rows]
        pending=sum(placement_remeasurement_needed(r) for r in results)
        missing=sum(included(r) and not finite(r,self.metric.currentData() or '') and not placement_remeasurement_needed(r) for r in results)
        self.detail.setText(('Last measured QC: ' if self.deferred_field() else '')+f'{w} warnings · {f} failed · {len(rows)} objects'
                            +('\nEdits saved. Measurements and QC update on publication.' if self.deferred_field() else '')
                            +(f'\n{pending} validated objects need publication to remeasure.' if pending else '')
                            +(f'\n{missing} validated objects have no value for this metric.' if missing else ''))
        record=self.geometry.correction_data if self.geometry else None
        a=record['alignment'] if record else {}
        names={'auto_suggested':'Suggested shift applied','auto_accepted':'Automatic shift applied','manual_reviewed':'Reviewed shift applied','alignment_unverified':'Held for manual alignment','alignment_reference_missing':'Structural reference missing','alignment_off':'Alignment off','calibrated_only':'Calibration applied'}
        applied=a.get('matrix_rc',[[1,0,0],[0,1,0],[0,0,1]])
        self.shift.setText(f"{names.get(a.get('status'),'Unavailable')} · x {applied[1][2]:.2f}, y {applied[0][2]:.2f} px"
                           +(f"\n{a['inliers']} of {a['votes']} estimates agree" if a.get('votes') else ''))
        held=a.get('accepted') is False
        self.align.setEnabled(bool(record));self.objects.setEnabled(usable)
        self.qc_next.setText('Exclude failed objects && next' if held else 'Apply QC decisions && next')
        choices=[] if 'pending' in states.values() else [self.session.image_choice(r,self.metric.currentData() or '') for r in rows]
        included_count=sum(v=='included' for v in states.values())
        excluded_count=sum(v=='excluded' for v in states.values())
        self.impact.setText(f'Enter: validate {len(rows)-included_count-excluded_count} remaining · keep {excluded_count} excluded.\n'
                            +('Using last measured QC. ' if self.deferred_field() else '')
                            +f"QC option: accept {choices.count('accept')} warnings · exclude {choices.count('exclude')} failures.")
        self.accept.setEnabled(usable and 'pending' not in states.values() and bool(self.metric.currentData()))
        self.qc_next.setEnabled(self.accept.isEnabled())
        self.paint_image()

    def paint_image(self,*unused):
        if self.signal is None or self.key is None:return
        vals=self.signal[np.isfinite(self.signal)]
        lo,hi=np.percentile(vals,[1,99.5]) if vals.size else (0,1)
        gray=np.clip(np.nan_to_num((self.signal-lo)/max(hi-lo,1e-9)),0,1)
        rgb=np.repeat((gray*255).astype(np.uint8)[:,:,None],3,axis=2)
        if not self.raw.isChecked() and self.geometry and (self.edit_id is None or self.canvas.tool!='outline'):
            if self.deferred_field():
                # Saved outlines are immediately visible; old measurement bands
                # must not appear to follow edits that have not been measured.
                if self._preview_layers is not None:
                    rgb=overlay_regions(rgb,self._preview_layers,{'membrane','outside','aggregate','halo','contour'})
                else:
                    rgb[boundary(self.labels>0)]=[90,223,237]
                    rgb[self.geometry.correction_arrays['manual_add']]=[230,90,90]
                    rgb[self.geometry.correction_arrays['manual_remove']]=[70,220,140]
            else:
                rgb=overlay_regions(rgb,self.geometry.layers(),{'membrane','outside','aggregate','halo','contour'})
        self.canvas.image_data(rgb,self.labels,self.states(self.key))
        self.legend.setText(('Cyan · editable outline     Dashed · saved outline' if self.deferred_field() else
                             'Cyan · editable outline     Dashed · measured outline') if self.edit_id is not None else
                            (('Provisional bands · fresh aggregate detection · measurements/QC pending publication' if self._preview_layers is not None else
                              'Saved outlines · band preview updating · measurements pending publication') if self.deferred_field() else
                             'Orange · surface band     Violet · local background     Red · aggregate'))
        if self.raw.isChecked() and self.edit_id is None:
            self.legend.setText('Raw fluorescence · region overlays hidden')

    def update_label_display(self,*unused):
        mode=self.label_mode.currentData()
        self.label_size.setEnabled(mode in ('selected','outside'))
        self.canvas.set_label_display(mode,self.label_size.currentData())
    def navigate(self,delta):
        self.at=max(0,min(len(self.order)-1,self.at+delta));self.show_field()
    def row(self,n):
        return next(r for r in self.groups[self.key] if int(float(r['vesicle_id']))==n)
    def choose_from_list(self,index):
        n=self.objects.itemData(index)
        if n is not None:self.pick_object(n,self.objects.mapToGlobal(self.objects.rect().bottomLeft()))
        else:
            self.canvas.selected=None;self.canvas.update();self.actions.setEnabled(False)
    def select_object(self,n):
        self.canvas.selected=n;self.canvas.update();self.objects.setCurrentIndex(self.objects.findData(n))
        self.actions.setEnabled(True);self.canvas.setFocus()
    def pick_object(self,n,point):
        if self.edit_id is not None or self.signal is None:return
        if self.canvas.label_mode=='centered':self.menu(n,point)
        else:self.select_object(n)
    def open_object_actions(self):
        if self.canvas.selected is not None:
            self.menu(self.canvas.selected,self.actions.mapToGlobal(self.actions.rect().bottomLeft()))
    def menu(self,n,point):
        if self.edit_id is not None or self.signal is None:return
        self.select_object(n)
        r=self.session.effective(self.row(n));metric=self.metric.currentData() or ''
        kind=status(r,metric);menu=ObjectMenu(self)
        menu.addSection(f"Object {n} · {'validated' if kind=='included' else kind}")
        from vesicle_review_session import edge_default
        if edge_default(r):menu.addAction('QC: mask touches image border · default exclusion').setEnabled(False)
        flags=unreviewed_flags(r,metric)
        if flags:menu.addAction(REASONS.get(flags[0],flags[0].replace('_',' '))).setEnabled(False)
        value=f'{float(r[metric]):.4g}' if finite(r,metric) else 'missing'
        menu.addAction(('Last measured value · ' if self.deferred_field() else 'Measured value · ')+value).setEnabled(False)
        if self.deferred_field():menu.addAction('Saved edits await measurement on publication').setEnabled(False)
        if placement_remeasurement_needed(r):menu.addAction('Publish to measure the reviewed placement').setEnabled(False)
        for key,label,fn,enabled in [('C','Change',lambda:self.begin_edit(n),self.geometry is not None and self.geometry.correction_data is not None),
            ('V','Validate in all metrics',lambda:self.decision(n,'include'),kind not in ('included','pending')),
            ('X','Exclude',lambda:self.decision(n,'exclude'),kind!='excluded')]:
            a=menu.addAction(label+'    '+key);a.setData(key);a.setEnabled(enabled);a.triggered.connect(fn)
        menu.exec(point)
    def decision(self,n,choice):
        try:
            self.session.decide([self.row(n)],self.metric.currentData(),choice)
            self.refresh();result=self.session.effective(self.row(n))
            self.message.setText(f'Object {n} · '+('validated in all metrics in this channel' if choice=='include' else 'excluded from every metric')
                                 +('. Publish to remeasure its reviewed placement.' if placement_remeasurement_needed(result) else ''))
        except (OSError,ValueError) as exc:QMessageBox.warning(self,'Review decision',str(exc))
    def object_shortcut(self,n,key):
        if self.key is None or self.edit_id is not None:return
        kind=self.states(self.key).get(n)
        if key=='C' and self.geometry and self.geometry.correction_data:self.begin_edit(n)
        elif key=='V' and kind not in ('included','pending'):self.decision(n,'include')
        elif key=='X' and kind!='excluded':self.decision(n,'exclude')
    def enter_action(self):
        if QApplication.activePopupWidget() or QApplication.activeModalWidget():return
        button=self.save_btn if self.edit_id is not None else self.accept
        if button.isVisible() and button.isEnabled():button.click()

    def approve(self,validate=False):
        next_key=self.order[self.at+1] if self.at+1<len(self.order) else None
        try:self.session.decide(self.groups[self.key],self.metric.currentData(),
            'validate_remaining' if validate else 'image','Validated remaining objects in image' if validate else 'Image approval')
        except (OSError,ValueError) as exc:QMessageBox.warning(self,'Image approval',str(exc));return
        self.reset_filter(prefer=next_key)
        if self.key is None or self.signal is not None:
            self.message.setText('Remaining objects validated. Exclusions preserved.' if validate else 'Image reviewed using QC decisions.')
    def undo_action(self):
        if self.edit_id is not None:self.canvas.undo_drag()
        else:self.undo_decision()
    def undo_decision(self):
        if self.session:
            try:self.session.undo()
            except (OSError,ValueError) as exc:
                QMessageBox.warning(self,'Undo was not saved',str(exc));return
            self.reset_filter(prefer=self.key)
    def begin_edit(self,n):
        from vesicle_outline import extract_outline
        try:
            pts=extract_outline(self.labels==n)
            arrays=self.geometry.correction_arrays
            self.canvas.begin(pts,arrays['manual_add'],arrays['manual_remove'])
        except ValueError as exc:QMessageBox.warning(self,'Outline unavailable',str(exc));return
        self.edit_id=n;self.tool.setCurrentIndex(0);self.tool_changed();self.reinstate.setChecked(True);self.refresh()
    def set_reach(self,value):
        self.canvas.reach=value
        for v,b in self.reach_buttons.items():b.setChecked(v==value)
        self.canvas.update()
    def tool_changed(self,*unused):
        self.canvas.tool=self.tool.currentData();outline=self.canvas.tool=='outline';self.reach.setVisible(outline)
        self.raw.setVisible(not (outline and self.edit_id is not None))
        self.edit_help.setText(('Drag inside to move the whole mask. Drag the rim to reshape a section.' if outline else 'Drag on pixels to change local background eligibility.')+' Press Enter to save.')
        self.paint_image();self.edit_buttons()
    def edit_buttons(self):
        self.undo_drag.setEnabled(bool(self.canvas.history));self.save_btn.setEnabled(bool(self.canvas.history))
        self.recheck_btn.setEnabled(bool(self.canvas.history) or self.deferred_field())
        self.back.setText('Discard && back' if self.canvas.history else 'Back to image')
    def back_to_image(self):
        self.edit_id=None;self.canvas.finish();self.raw.show();self.refresh()
    def save_edit(self,check=False):
        from vesicle_alignment import transform_points
        n=self.edit_id;updates={}
        if not np.array_equal(self.canvas.points,self.canvas.start):
            matrix=self.geometry.correction_data['alignment']['matrix_rc']
            native=transform_points(self.canvas.points,np.linalg.inv(matrix))
            updates['outlines']={str(n):native.tolist()}
        if not check:
            try:
                labels,measured=stage_object(self.session,self.groups[self.key],updates,
                    labels=self.geometry.labels,measured=self.geometry.measured,
                    matrix=self.geometry.correction_data['alignment']['matrix_rc'],
                    arrays=(self.canvas.add,self.canvas.remove),object_id=n,
                    metric=self.metric.currentData(),reinstate=self.reinstate.isChecked())
            except Exception as exc:
                QMessageBox.warning(self,'Edit was not saved',str(exc));return
            self.invalidate_band_preview()
            self.geometry.labels,self.geometry.measured=labels,measured
            self.labels=measured
            self.geometry.correction_arrays['manual_add']=self.canvas.add.copy()
            self.geometry.correction_arrays['manual_remove']=self.canvas.remove.copy()
            self.edit_id=None;self.canvas.finish();self.raw.show();self.refresh();self.canvas.setFocus()
            choice=' Validated in all metrics.' if self.reinstate.isChecked() else ' Existing review choice kept.'
            self.message.setText(f'Object {n} saved.'+choice+' Updating band preview; measurements update on publication.')
            self.queue_band_preview()
            return
        if self.apply_edit(updates,arrays=(self.canvas.add,self.canvas.remove),object_id=n,metric=self.metric.currentData(),reinstate=self.reinstate.isChecked()):
            self.raw.show()
            if self.reinstate.isChecked():
                result=self.session.effective(self.row(n));metric=self.metric.currentData()
                value=f'{float(result[metric]):.4g}' if finite(result,metric) else 'missing'
                self.message.setText(f'Object {n} validated in all metrics. Remeasured value: {value}.')
    def apply_edit(self,updates,**kwargs):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:recheck(self.session,self.groups[self.key],self.tab.mask_dir_edit.text(),self.tab.signal_dir_edit.text(),updates,**kwargs)
        except Exception as exc:
            QMessageBox.warning(self,'Field correction was not saved',str(exc));return False
        finally:QApplication.restoreOverrideCursor()
        self.message.setText('Field remeasured. Updated values and QC are ready for review.')
        self.show_field();return True
    def inspect_alignment(self):
        from vesicle_correction_gui import CorrectionReviewDialog
        import tempfile
        if not self.geometry or not self.geometry.correction_data:return
        # Preview field edits separately before committing to the canonical review draft.
        import shutil
        with tempfile.TemporaryDirectory() as t:
            staging=Path(t);shutil.copytree(self.session.prepare_overrides(),staging,dirs_exist_ok=True)
            dlg=CorrectionReviewDialog(self.session.directory,self.tab.mask_dir_edit.text(),self.tab.signal_dir_edit.text(),
                self.mask_path,self.signal_path,self.geometry,self,draft_dir=staging,initial_object='field')
            if dlg.exec() and dlg.queued_artifact:
                cfg=json.loads((staging/dlg.queued_artifact).read_text())
                self.apply_edit({'shift_rc':cfg.get('shift_rc'),'halo_mode':cfg['halo_mode']},arrays=(dlg.add,dlg.remove))
    def continue_plot(self):
        if self.key:
            j=self.tab.channel_combo.findData(self.key[1])
            if j>=0:self.tab.channel_combo.setCurrentIndex(j)
        self.tab.complete_validation()
    def publish_run(self,recover=False):
        s=self.session
        if not s or (not recover and not s.dirty):return
        target=next_revision(s.directory)
        if recover:
            path=QFileDialog.getExistingDirectory(self,'Select the retained pending review folder',str(s.directory.parent))
            if not path:return
            worker=RecoveryWorker((s,path,target),self)
        else:
            worker=PublishWorker(s,self.tab.mask_dir_edit.text(),self.tab.signal_dir_edit.text(),target,self)
            worker.message.connect(self.message.setText)
        self.tab.review_queue.worker=worker
        self.tab.setEnabled(False);self.message.setText('Publishing reviewed results…')
        def done(ok,result):
            worker.wait();self.tab.setEnabled(True)
            if ok:
                self.tab.csv_dir_edit.setText(result);self.tab.load_validation_data()
                self.message.setText('Published '+Path(result).name)
            else:
                QMessageBox.warning(self,'Publication failed · draft retained',result)
        worker.result.connect(done);worker.start()
