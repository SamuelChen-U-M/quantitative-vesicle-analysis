"""Step 4 controls and Step 5 correction review. No Qt imports in the engine."""
import argparse
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
import numpy as np
from PyQt6.QtCore import Qt,QThread,pyqtSignal
from PyQt6.QtGui import QShortcut,QKeySequence
from PyQt6.QtWidgets import (QWidget,QGroupBox,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,
    QComboBox,QCheckBox,QDoubleSpinBox,QPushButton,QLineEdit,QFileDialog,QDialog,QMessageBox,QProgressBar,QScrollArea)


class CorrectionControls(QGroupBox):
    def __init__(self,parent=None):
        super().__init__('Channel alignment and clean background',parent)
        form=QFormLayout(self)
        self.alignment=QComboBox()
        for caption,value in [('Automatic: shared-structure consensus','auto'),('Use saved calibration only','calibrated'),('Off: channels already aligned','off')]:
            self.alignment.addItem(caption,value)
        form.addRow('Alignment:',self.alignment)
        self.calibration=QLineEdit();row=QHBoxLayout();row.addWidget(self.calibration)
        button=QPushButton('Browse…');button.clicked.connect(self.pick_calibration);row.addWidget(button)
        create=QPushButton('Create from landmarks…');create.clicked.connect(self.create_calibration);row.addWidget(create)
        form.addRow('Calibration JSON (optional):',row)
        self.background=QCheckBox('Exclude large bright aggregates and require adequate clean background')
        self.background.setChecked(True);form.addRow(self.background)
        self.halo=QComboBox()
        for caption,value in [('Auto: SUPER only','auto'),('On','on'),('Off','off')]:self.halo.addItem(caption,value)
        form.addRow('Halo-aware background:',self.halo)
        self.fields={}
        for name,caption,value,low,high in [
            ('alignment_max_shift_um','Maximum residual shift (µm)',2.,.1,20.),
            ('aggregate_threshold_sigma','Bright aggregate threshold (noise units)',8.,3.,50.),
            ('aggregate_min_area_um2','Minimum aggregate area (µm²)',1.,.01,100.),
            ('aggregate_margin_um','Aggregate margin (µm)',.35,0.,10.),
            ('background_scale_um','Background model scale (µm)',12.,2.,200.),
            ('halo_max_extent_um','Maximum halo search from contour (µm)',4.,1.,30.),
            ('background_min_coverage','Minimum angular coverage',.5,.1,1.)]:
            widget=QDoubleSpinBox();widget.setRange(low,high);widget.setDecimals(2);widget.setValue(value)
            self.fields[name]=widget;form.addRow(caption,widget)
        hint=QLabel('Automatic alignment needs a structural image and several matching objects. Uncertain alignment or insufficient background is flagged. Halos are excluded from background; optical crosstalk within the membrane is not corrected. Review in Step 5.')
        hint.setWordWrap(True);form.addRow(hint)

    def pick_calibration(self):
        path,_=QFileDialog.getOpenFileName(self,'Select calibration','','JSON (*.json)')
        if path:self.calibration.setText(path)

    def create_calibration(self):
        source,_=QFileDialog.getOpenFileName(self,'Select matched landmark JSON','','JSON (*.json)')
        if not source:return
        try:
            from calibrate_channels import build_calibration
            result=build_calibration(json.loads(Path(source).read_text(encoding='utf-8')))
            target,_=QFileDialog.getSaveFileName(self,'Save validated calibration','channel_calibration.json','JSON (*.json)')
            if target:
                Path(target).write_text(json.dumps(result,indent=2),encoding='utf-8');self.calibration.setText(target)
        except Exception as exc:QMessageBox.warning(self,'Calibration could not be created',str(exc))

    def arguments(self):
        args=['--alignment-mode',str(self.alignment.currentData()),'--halo-mode',str(self.halo.currentData())]
        if self.background.isChecked():args.append('--background-correction')
        if self.calibration.text().strip():args+=['--alignment-calibration',self.calibration.text().strip()]
        for key,widget in self.fields.items():args+=['--'+key.replace('_','-'),str(widget.value())]
        return args

    def settings(self):
        return dict(alignment_mode=self.alignment.currentData(), alignment_calibration=self.calibration.text(),
                    background_correction=self.background.isChecked(), halo_mode=self.halo.currentData(),
                    **{key:widget.value() for key,widget in self.fields.items()})

    def restore(self, data):
        for key,widget in [('alignment_mode',self.alignment),('halo_mode',self.halo)]:
            if key in data:widget.setCurrentIndex(max(0,widget.findData(data[key])))
        if 'alignment_calibration' in data:self.calibration.setText(data['alignment_calibration'] or '')
        if 'background_correction' in data:self.background.setChecked(bool(data['background_correction']))
        for key,widget in self.fields.items():
            if key in data:widget.setValue(float(data[key]))


class BeadControls(QGroupBox):
    def __init__(self,parent=None):
        super().__init__('DIC bead surface capture',parent)
        form=QFormLayout(self);self.fields={}
        for key,label,default in [('bead_surface_inner_um','Surface capture inward (µm)',1.2),
                                   ('bead_surface_outer_um','Surface capture outward (µm)',1.4),
                                   ('bead_background_gap_um','Guard beyond surface (µm)',.7),
                                   ('bead_background_width_um','Background annulus width (µm)',2.5),
                                   ('bead_ring_search_um','Ring diagnostic search (µm)',2.5)]:
            widget=QDoubleSpinBox();widget.setRange(.05,20.);widget.setDecimals(2);widget.setValue(default)
            self.fields[key]=widget;form.addRow(label,widget)
        hint=QLabel('Uses the reviewed DIC mask, with one fixed capture band for all beads. '
                    'Background stays outside every bead’s surface and guard. '
                    'Ring profiles check capture and field alignment; weak rings remain measurable when alignment is established. '
                    'The interior is a bead core, not a lumen. Auto halo mode remains SUPER-only.')
        hint.setWordWrap(True);form.addRow(hint)

    def arguments(self):
        return [item for key,widget in self.fields.items() for item in ('--'+key.replace('_','-'),str(widget.value()))]

    def settings(self):return {key:widget.value() for key,widget in self.fields.items()}

    def restore(self,data):
        for key,widget in self.fields.items():
            if key in data:widget.setValue(float(data[key]))


class RecalculateWorker(QThread):
    result=pyqtSignal(bool,str)
    message=pyqtSignal(str)
    def __init__(self,args,parent=None):super().__init__(parent);self.args=args
    def run(self):
        from vesicle_corrections import rerun_review
        try:self.result.emit(True,rerun_review(*self.args,progress_callback=self.message.emit))
        except Exception as exc:self.result.emit(False,str(exc))


class CorrectionReviewDialog(QDialog):
    """Edits are tentative until recalculation into a new, complete run succeeds."""
    def __init__(self,directory,mask_dir,signal_dir,mask_path,signal_path,review,parent=None,draft_dir=None,initial_object=None):
        super().__init__(parent)
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg,NavigationToolbar2QT
        from vesicle_io import load_signal,load_mask
        self.directory,self.mask_dir,self.signal_dir=map(Path,(directory,mask_dir,signal_dir))
        self.mask_path,self.signal_path=Path(mask_path),Path(signal_path)
        self.source=review.correction_data;self.saved=review.correction_arrays
        self.settings=dict(review.settings);self.result_directory=None;self.worker=None
        self.draft_dir=Path(draft_dir) if draft_dir else None;self.queued_artifact=None
        for key in ('alignment_calibration','correction_overrides','metadata_manifest','analysis_plan'):
            recorded=self.settings.get(key)
            if recorded and not Path(recorded).exists():
                candidate=self.directory/Path(str(recorded).replace('\\','/')).name
                if candidate.exists():self.settings[key]=str(candidate)
        self.setWindowTitle('Review channel alignment and background exclusions')
        self.resize(1180,820)
        layout=QVBoxLayout(self);body=QHBoxLayout();layout.addLayout(body)
        controls=QWidget();self.controls=controls;form=QFormLayout(controls)
        scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(controls)
        scroll.setMinimumWidth(390);scroll.setMaximumWidth(440);body.addWidget(scroll,0)
        self.manual=QCheckBox('Use reviewed shift instead of automatic alignment')
        self.manual.setChecked(self.source['alignment']['status']=='manual_reviewed')
        form.addRow(self.manual)
        self.suggested=QPushButton('Preview suggested field shift')
        self.suggested.setToolTip('Shows the stored candidate as a manual preview. Check several objects before saving; this is not automatic approval.')
        self.suggested.setEnabled(self.source['alignment'].get('inliers',0)>=2)
        self.suggested.clicked.connect(self.use_suggested_shift);form.addRow(self.suggested)
        self.dy,self.dx=QDoubleSpinBox(),QDoubleSpinBox()
        for name,widget,key in [('Residual vertical shift (px)',self.dy,'dy_px'),('Residual horizontal shift (px)',self.dx,'dx_px')]:
            widget.setRange(-100,100);widget.setDecimals(2);widget.setSingleStep(.1)
            widget.setValue(float(self.source['alignment'].get(key,0)) if self.source['alignment']['accepted'] else 0.)
            form.addRow(name,widget)
        self.halo=QComboBox()
        for label,value in [('SUPER only','auto'),('On','on'),('Off for this image','off')]:self.halo.addItem(label,value)
        self.halo.setCurrentIndex(max(0,self.halo.findData(self.source.get('halo_mode','auto'))));form.addRow('Halo estimation:',self.halo)
        self.object=QComboBox()
        for key in self.source['objects']:self.object.addItem(f'Object {key}',int(key))
        self.object.addItem('Whole field',None)
        self.object.currentIndexChanged.connect(self.draw)
        form.addRow('Inspect:',self.object)
        self.tool=QComboBox()
        self.tool.addItems(['Inspect','Paint background exclusion','Restore background eligibility'])
        form.addRow('Brush:',self.tool)
        self.radius=QDoubleSpinBox();self.radius.setRange(1,50);self.radius.setValue(5);form.addRow('Brush radius (px):',self.radius)
        self.add=self.saved.get('manual_add',np.zeros(self.saved['aligned_labels'].shape,bool)).copy()
        self.remove=self.saved.get('manual_remove',np.zeros_like(self.add)).copy()
        self.history=[];self.painting=False;self.context=None
        undo=QPushButton('Undo brush action');undo.clicked.connect(self.undo);form.addRow(undo)
        self.undo_shortcut=QShortcut(QKeySequence.StandardKey.Undo,self);self.undo_shortcut.activated.connect(self.undo)
        self.toggles={}
        for name,label in [('original','Original structural boundary'),('contour','Aligned measurement contour'),
                           ('membrane','Surface / membrane band'),('lumen','Interior / core'),('surface_guard','Bead background protection'),('aggregate','Aggregate exclusions'),('halo','Halo exclusions'),('outside','Usable background')]:
            cb=QCheckBox(label);cb.setChecked(name not in ('lumen','surface_guard'))
            cb.toggled.connect(self.draw);form.addRow(cb);self.toggles[name]=cb
        preview=QPushButton('Update preview');preview.clicked.connect(self.preview);form.addRow(preview)
        self.note=QLabel();self.note.setWordWrap(True);self.note.setMaximumWidth(350)
        self.note.setMinimumHeight(230);self.note.setAlignment(Qt.AlignmentFlag.AlignTop);form.addRow(self.note)
        self.figure=Figure(figsize=(8,7));self.canvas=FigureCanvasQTAgg(self.figure)
        plot=QVBoxLayout();self.toolbar=NavigationToolbar2QT(self.canvas,self)
        plot.addWidget(self.toolbar);plot.addWidget(self.canvas,1);body.addLayout(plot,1)
        self.canvas.mpl_connect('button_press_event',self.press)
        self.canvas.mpl_connect('motion_notify_event',self.move)
        self.canvas.mpl_connect('button_release_event',self.release)
        self.bar=QProgressBar();self.bar.setVisible(False);layout.addWidget(self.bar)
        footer=QHBoxLayout();layout.addLayout(footer)
        self.apply=QPushButton('Save edits and return to review queue' if self.draft_dir else 'Save corrections and recalculate into a new Results folder')
        self.apply.clicked.connect(self.stage_changes if self.draft_dir else self.recalculate);footer.addWidget(self.apply)
        self.close_button=QPushButton('Close');self.close_button.clicked.connect(self.reject);footer.addWidget(self.close_button)
        self.image,_=load_signal(self.signal_path,self.settings.get('signal_plane'),self.settings.get('signal_channel_index'),self.settings.get('signal_projection','none'))
        self.labels=load_mask(self.mask_path)
        self.retained_override={}
        previous=self.draft_dir or self.settings.get('correction_overrides')
        if previous:
            from vesicle_corrections import read_override
            data,add,remove=read_override(previous,self.source['key'],self.source['input_hashes'],self.labels.shape)
            self.retained_override={k:v for k,v in data.items() if k in ('outlines','assess_suggestion')}
            if 'shift_rc' in data:
                self.manual.setChecked(True);self.dy.setValue(data['shift_rc'][0]);self.dx.setValue(data['shift_rc'][1])
            if 'halo_mode' in data:self.halo.setCurrentIndex(max(0,self.halo.findData(data['halo_mode'])))
            if add is not None:self.add,self.remove=add,remove
        if initial_object is not None:
            self.object.blockSignals(True);self.object.setCurrentIndex(max(0,self.object.findData(None if initial_object=='field' else initial_object)));self.object.blockSignals(False)
        self.initial_override={**self.override(),'add':self.add.copy(),'remove':self.remove.copy()}
        self.preview()

    def use_suggested_shift(self):
        self.manual.setChecked(True)
        self.dy.setValue(float(self.source['alignment'].get('dy_px',0)))
        self.dx.setValue(float(self.source['alignment'].get('dx_px',0)))
        self.object.setCurrentIndex(self.object.findData(None))
        self.preview()

    def override(self):
        data={**getattr(self,'retained_override',{}),'halo_mode':str(self.halo.currentData()),'add':self.add,'remove':self.remove}
        if self.manual.isChecked():data['shift_rc']=[self.dy.value(),self.dx.value()]
        return data

    def preview(self):
        from vesicle_corrections import CorrectionRun
        from vesicle_regions import CompartmentGeometry
        self.context=None
        try:
            settings=dict(self.settings)
            if self.source.get('reference_path'):
                # Prefer relocated current dataset's Segmentation folder if necessary.
                ref=Path(self.source['reference_path'])
                if not ref.is_file():ref=self.mask_dir.parent/'Segmentation'/Path(str(ref).replace('\\','/')).name
                settings['reference_dir']=str(ref.parent)
            settings['correction_overrides']=None
            self.active_settings=settings
            g=CompartmentGeometry(**{k:float(settings[k]) for k in CompartmentGeometry.__dataclass_fields__})
            entries={int(k):dict(v) for k,v in self.source.get('source_placements',{}).items()}
            self.context=CorrectionRun(self.mask_path,self.signal_path,self.labels,self.image,
                self.saved['source_measurement_labels'],{'objects':entries} if entries else None,g,
                argparse.Namespace(**settings),self.source['channel'],self.override())
            if self.context.hashes != self.source['input_hashes']:
                raise ValueError('An input or calibration changed since measurement. Rerun Step 4 before editing these corrections.')
            self.draw()
        except Exception as exc:
            self.context=None
            QMessageBox.warning(self,'Preview unavailable',str(exc))

    def draw(self,*args):
        if self.context is None:return
        from vesicle_review import boundary,contour_pixels,overlay_regions
        limits=None
        if hasattr(self,'ax'):
            limits=(self.ax.get_xlim(),self.ax.get_ylim())
            self.ax.clear();self.profile_ax.clear()
        else:
            grid=self.figure.add_gridspec(2,1,height_ratios=[3,1])
            self.ax=self.figure.add_subplot(grid[0]);self.profile_ax=self.figure.add_subplot(grid[1])
        finite=self.image[np.isfinite(self.image)];lo,hi=np.percentile(finite,[1,99.7])
        gray=np.clip((self.image-lo)/max(hi-lo,1e-9),0,1)
        rgb=np.repeat((255*np.sqrt(gray)).astype(np.uint8)[...,None],3,axis=2)
        c=self.context;selected=self.object.currentData()
        layers={name:np.zeros(self.labels.shape,bool) for name in ('membrane','lumen','outside','contour')}
        layers.update(original=boundary(self.labels>0),aggregate=c.scene.aggregate,halo=c.scene.halo)
        layers['surface_guard']=c.scene.surface_guard & (c.measured==0)
        if selected in c.scene.records:
            self.profile_ax.set_axis_on()
            rec=c.scene.records[selected]
            for name in ('membrane','lumen','outside'):layers[name]=rec['regions'][name]
            points=c.placements.get(selected,{}).get('contour')
            layers['contour']=boundary(c.measured==selected) if points is None else contour_pixels(points,self.labels.shape)
            distances=rec.get('profile_distance_um',[])
            for values in rec.get('profile_excess',[]):
                self.profile_ax.plot(distances,[np.nan if v is None else v for v in values],alpha=.5,lw=1)
            self.profile_ax.axhline(0,color='black',lw=.8)
            self.profile_ax.set(xlabel='Distance outside contour (µm)',ylabel='Excess above\nlocal model (counts)')
            if 'ring' in rec:
                self.profile_ax.clear()
                ring=rec['ring'];x=np.array(ring['offsets_px'])*c.geometry.micron_per_pixel
                if ring['profile_median']:self.profile_ax.plot(x,ring['profile_median'],color='black',lw=1)
                self.profile_ax.axvspan(-self.settings['bead_surface_inner_um'],self.settings['bead_surface_outer_um'],color='orange',alpha=.2,label='Fixed surface band')
                self.profile_ax.axvline(self.settings['bead_surface_outer_um']+self.settings['bead_background_gap_um'],color='purple',ls='--',label='Background starts')
                self.profile_ax.set(xlabel='Distance from DIC mask edge (µm)',ylabel='Median profile\n(raw counts)')
                self.profile_ax.legend(fontsize=7,loc='upper left')
            elif not distances:self.profile_ax.text(.5,.5,'Halo profiling is off for this image',transform=self.profile_ax.transAxes,ha='center')
            values=self.image[rec['regions']['outside']]
            after=float(np.median(values)) if len(values) else float('nan')
            retained=rec['regions']['outside_valid_fraction']
            support=(len(values)>=c.options.min_region_pixels and retained>=getattr(c.options,'min_outside_valid_fraction',.7)
                     and rec['coverage']>=getattr(c.options,'background_min_coverage',.5))
            self.note.setText(f"Alignment: {c.alignment['status']}\n"
                f"Supporting landmarks: {c.alignment.get('inliers',0)}\n"
                f"Background before: {rec['before_median']:.2f}\nBackground candidate after: {after:.2f}\n"
                f"Clean pixels: {len(values)}; angular coverage: {rec['coverage']:.0%}\n"
                f"Background retained: {retained:.1%} (minimum {getattr(c.options,'min_outside_valid_fraction',.7):.0%})\n"
                f"Background support checks pass: {support}; aggregate contact: {rec['contact']}\n"
                f"Unresolved halo sectors: {rec.get('halo_unresolved_sectors',0)}\n"
                "Brush edits affect background only. Update preview after editing. Results are unchanged until recalculation finishes.")
            if 'ring' in rec:
                self.note.setText(self.note.text()+f"\nSurface capture: {'outside band — review required' if rec['surface_capture_failed'] else 'fixed band'}; ring support {rec['ring']['coverage']:.0%}")
        else:
            for label_id,rec in c.scene.records.items():
                for name in ('membrane','lumen','outside'):layers[name]|=rec['regions'][name]
                points=c.placements.get(label_id,{}).get('contour')
                layers['contour']|=boundary(c.measured==label_id) if points is None else contour_pixels(points,self.labels.shape)
            self.profile_ax.text(.5,.5,'Select an object to inspect its radial profile.',ha='center',va='center',transform=self.profile_ax.transAxes)
            self.profile_ax.set_axis_off()
            self.note.setText(f"Field alignment: {c.alignment['status']}\nCheck the surface capture across several objects before saving a reviewed shift.\n"
                              f"{len(c.scene.records)} objects in this field. Brush edits and shifts are draft changes until the reviewed run is published.")
        rgb=overlay_regions(rgb,layers,{k for k,v in self.toggles.items() if v.isChecked()},.35)
        # Pending manual edits are visible immediately without running the detector per mouse move.
        rgb[self.add]=(255,60,60);rgb[self.remove]=(80,255,100)
        self.ax.imshow(rgb);self.ax.set_axis_off()
        if limits:self.ax.set_xlim(limits[0]);self.ax.set_ylim(limits[1])
        self.figure.tight_layout();self.canvas.draw_idle()

    def press(self,event):
        if event.inaxes is not getattr(self,'ax',None) or event.button!=1 or self.tool.currentIndex()==0 or self.toolbar.mode:return
        self.history.append((self.add.copy(),self.remove.copy()));self.history=self.history[-20:]
        self.painting=True;self.move(event)
    def move(self,event):
        if not self.painting or event.inaxes is not self.ax or event.xdata is None:return
        yy,xx=np.indices(self.add.shape);brush=(yy-event.ydata)**2+(xx-event.xdata)**2<=self.radius.value()**2
        if self.tool.currentIndex()==1:self.add[brush]=True;self.remove[brush]=False
        else:self.remove[brush]=True;self.add[brush]=False
        self.draw()
    def release(self,event):self.painting=False
    def undo(self):
        if self.history:self.add,self.remove=self.history.pop();self.preview()

    def stage_changes(self):
        self.preview()
        if self.context is None:return
        current=self.override();initial=self.initial_override
        unchanged=(all(np.array_equal(current[k],initial[k]) for k in ('add','remove')) and
                   {k:v for k,v in current.items() if k not in ('add','remove')}=={k:v for k,v in initial.items() if k not in ('add','remove')})
        if unchanged:self.accept();return
        self.draft_dir.mkdir(parents=True,exist_ok=True)
        data={k:v for k,v in self.override().items() if k not in ('add','remove')}
        data['input_hashes']=self.context.hashes
        npz=self.draft_dir/(self.context.key+'.tmp.npz')
        np.savez_compressed(npz,add=self.add,remove=self.remove)
        npz.replace(self.draft_dir/(self.context.key+'.npz'))
        temporary=self.draft_dir/(self.context.key+'.tmp')
        temporary.write_text(json.dumps(data,indent=2),encoding='utf-8')
        temporary.replace(self.draft_dir/(self.context.key+'.json'))
        self.queued_artifact=self.context.artifact_file
        self.accept()

    def recalculate(self):
        self.preview()
        if self.context is None:return
        stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        overrides=self.directory.parent/f'Review_edits_{stamp}';overrides.mkdir()
        old=self.settings.get('correction_overrides')
        if old and Path(old).is_dir():shutil.copytree(old,overrides,dirs_exist_ok=True)
        data={k:v for k,v in self.override().items() if k not in ('add','remove')}
        data['input_hashes']=self.context.hashes
        (overrides/(self.context.key+'.json')).write_text(json.dumps(data,indent=2),encoding='utf-8')
        np.savez_compressed(overrides/(self.context.key+'.npz'),add=self.add,remove=self.remove)
        destination=self.directory.parent/f'{self.directory.name}_reviewed_{stamp}'
        self.apply.setEnabled(False);self.close_button.setEnabled(False);self.bar.setVisible(True);self.bar.setRange(0,0)
        self.controls.setEnabled(False);self.canvas.setEnabled(False)
        self.worker=RecalculateWorker((self.directory,self.mask_dir,self.signal_dir,overrides,destination),self)
        self.worker.message.connect(self.note.setText);self.worker.result.connect(self.done_recalculating);self.worker.start()

    def done_recalculating(self,ok,message):
        self.worker.wait()
        self.bar.setVisible(False);self.apply.setEnabled(True);self.close_button.setEnabled(True)
        self.controls.setEnabled(True);self.canvas.setEnabled(True)
        if ok:self.result_directory=message;self.accept()
        else:QMessageBox.warning(self,'Recalculation failed; previous results preserved',message)

    def reject(self):
        if self.worker is None or not self.worker.isRunning():super().reject()

    def closeEvent(self,event):
        if self.worker is not None and self.worker.isRunning():event.ignore()
        else:super().closeEvent(event)
