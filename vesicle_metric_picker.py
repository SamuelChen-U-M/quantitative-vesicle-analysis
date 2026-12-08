"""Availability of Step 6 measures for the actual channel, including older CSVs."""
import math
from PyQt6.QtCore import QEvent
from PyQt6.QtWidgets import QComboBox,QToolTip


class MetricPicker(QComboBox):
    def __init__(self):
        super().__init__()
        self.view().viewport().installEventFilter(self)

    def eventFilter(self,obj,event):
        if event.type()==QEvent.Type.ToolTip and obj==self.view().viewport():
            index=self.view().indexAt(event.pos())
            if index.isValid():
                tip=self.model().item(index.row()).toolTip()
                if tip:
                    QToolTip.showText(event.globalPos(),tip,obj)
                    return True
        return super().eventFilter(obj,event)


def metric_reason(metric,keys,finite_keys,settings):
    if metric.startswith('---'):return 'Metric group'
    if metric in finite_keys:return ''
    mode=settings.get('object_type')
    if settings.get('measurement_mode')=='segmentation':return 'This run measured segmentation counts and morphology only.'
    if mode in ('super','bead') and metric.startswith('lumen_'):return 'This object has a solid core. Lumen measurements are unavailable.'
    if mode and mode!='bead' and metric.startswith('surface_'):return 'This surface metric requires the DIC bead measurement mode.'
    if settings.get('membrane_method') in ('band','profile') and metric.startswith('membrane_fit_'):return 'Step 4 did not use the membrane fit method.'
    if settings.get('membrane_method')=='band' and metric.startswith('membrane_profile_'):return 'Step 4 used the surface band method.'
    if metric.startswith('glcm_') and settings.get('texture') is False:return 'Texture measurements were turned off in Step 4.'
    if metric.startswith('speckle_') and settings.get('speckles') is False:return 'Speckle detection was turned off in Step 4.'
    if metric not in keys:return 'This measurement column is absent from the selected data.'
    return 'No finite measured values for this metric in the selected channel.'


def update_picker(combo, rows, fields, channel, settings):
    selected=[r for r in rows if not channel or str(r.get('signal_channel','')).casefold()==channel.casefold()]
    seen=set()
    for i in range(combo.count()):
        metric=combo.itemText(i).split()[0]
        if metric not in fields:continue
        for r in selected:
            try:value=float(r.get(metric))
            except (TypeError,ValueError):continue
            if math.isfinite(value):
                seen.add(metric);break
    first=-1
    for i in range(combo.count()):
        item=combo.model().item(i)
        reason=metric_reason(item.text().split()[0],fields,seen,settings)
        item.setEnabled(not reason);item.setToolTip(reason)
        if not reason and first<0:first=i
    current=combo.currentIndex()
    if current<0 or not combo.model().item(current).isEnabled():combo.setCurrentIndex(first)
    combo.setToolTip('No measured values available in this channel.' if first<0 else '')
