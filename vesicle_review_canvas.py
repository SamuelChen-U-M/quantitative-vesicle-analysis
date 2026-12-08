"""Native field canvas and smooth single-object editing in signal-pixel coordinates."""
import numpy as np
from PyQt6.QtCore import Qt, QRectF, QPointF, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF, QPainterPath, QFont, QFontInfo, QFontMetrics
from PyQt6.QtWidgets import QWidget
from vesicle_outline import nearest_edge, bend_weights, rasterize
from vesicle_review_labels import object_boxes, place_callouts

MARKS={'ready':'○ ','warning':'! ','failed':'◆ ','included':'V ','excluded':'× ','accepted':'✓ ','pending':'↻ '}
COLORS={'ready':'#d7e5ed','failed':'#922f3c','warning':'#ffe4a0','included':'#166052','excluded':'#653886',
        'accepted':'#2b6756','pending':'#355688'}


class FieldCanvas(QWidget):
    objectClicked=pyqtSignal(int,object)
    actionsRequested=pyqtSignal(int,object)
    labelsInListOnly=pyqtSignal(int)
    changed=pyqtSignal()
    notice=pyqtSignal(str)
    shortcut=pyqtSignal(int,str)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(240,240)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.image=None
        self.points=None
        self.selected=None
        self.drag=None
        self.hover=None
        self.tool='outline'
        self.reach=.24
        self.history=[]
        self.label_mode='centered'
        self.label_size='small'
        self._layout_key=None
        self._callouts={}
        self._omitted=0

    def image_data(self, pixels, labels, statuses):
        arr=np.ascontiguousarray(pixels,dtype=np.uint8)
        h,w=arr.shape[:2]
        self.image=QImage(arr.data,w,h,arr.strides[0],QImage.Format.Format_RGB888).copy()
        self.labels=labels
        self.statuses=statuses
        self.boxes=object_boxes(labels)
        self._layout_key=None
        self.centers={}
        for n in statuses:
            if n in self.boxes:
                a,b,c,d=(int(v+.5) for v in self.boxes[n])
                y,x=np.nonzero(labels[b:d,a:c]==n)
                self.centers[n]=(float(a+x.mean()),float(b+y.mean()))
        self.update()

    def set_label_display(self,mode,size):
        self.label_mode,self.label_size=mode,size
        self.update()

    def callout_font(self):
        font=QFont(self.font())
        standard=max(14,QFontInfo(font).pixelSize())
        font.setPixelSize(max(11,round(standard*.84)) if self.label_size=='small' else standard)
        return font

    def callouts(self):
        if self.image is None or self.points is not None or self.label_mode not in ('selected','outside'):
            return {}
        key=(self.width(),self.height(),self.label_mode,self.label_size,self.selected,self.font().toString(),self.logicalDpiY())
        if key!=self._layout_key:
            s,l,t=self.geometry_map()
            boxes={n:(a*s+l,b*s+t,c*s+l,d*s+t) for n,(a,b,c,d) in self.boxes.items()}
            order=[self.selected] if self.selected in self.centers else []
            if self.label_mode=='outside':
                order.extend(n for n in sorted(self.centers) if n!=self.selected)
            fm=QFontMetrics(self.callout_font(),self)
            sizes={n:(fm.horizontalAdvance(MARKS[self.statuses[n]].rstrip()+str(n))+8,fm.height()+3) for n in order}
            self._callouts=place_callouts(boxes,sizes,(self.width(),self.height()),max(2.5,min(8.,2.5*s)))
            self._chip_text = {n: MARKS[self.statuses[n]].rstrip()+str(n) for n in order}
            if len(self._callouts) < len(order):
                # In a dense field keep IDs legible and outside every membrane.
                compact = {n:(fm.horizontalAdvance(str(n))+8, fm.height()+3) for n in order}
                fallback = place_callouts(boxes,compact,(self.width(),self.height()),max(2.5,min(8.,2.5*s)))
                if len(fallback) > len(self._callouts):
                    self._callouts = fallback
                    self._chip_text = {n:str(n) for n in order}
            self._layout_key=key
        return self._callouts

    def begin(self, points, add, remove):
        self.points=points.copy(); self.start=points.copy()
        self.add=add.copy(); self.remove=remove.copy()
        self.initial_masks=(add.copy(),remove.copy())
        self.history=[];self.drag=None;self.hover=None
        self.fit_edit();self.update()

    def fit_edit(self):
        low=self.points.min(axis=0);high=self.points.max(axis=0)
        size=max(high-low)+65
        center=(high+low)/2
        self.crop=QRectF(center[1]-size/2,center[0]-size/2,size,size)

    def finish(self):
        self.points=None;self.drag=None;self.hover=None;self.history=[];self.unsetCursor();self.update()

    def geometry_map(self):
        h,w=self.labels.shape
        src=self.crop if self.points is not None else QRectF(-.5,-.5,w,h)
        scale=min(self.width()/src.width(),self.height()/src.height())
        left=(self.width()-src.width()*scale)/2-src.left()*scale
        top=(self.height()-src.height()*scale)/2-src.top()*scale
        return scale,left,top

    def image_pos(self,pos):
        s,l,t=self.geometry_map()
        return np.array([(pos.y()-t)/s,(pos.x()-l)/s])

    def paintEvent(self,event):
        p=QPainter(self);p.fillRect(self.rect(),QColor('#191c20'))
        if self.image is None:return
        s,l,t=self.geometry_map()
        p.translate(l,t);p.scale(s,s)
        p.drawImage(QRectF(-.5,-.5,self.image.width(),self.image.height()),self.image)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.points is not None:
            for points,color,style in [(self.start,'#ffffff',Qt.PenStyle.DashLine),(self.points,'#5adfed',Qt.PenStyle.SolidLine)]:
                pen=QPen(QColor(color),2/s,style);pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                p.setPen(pen);p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPolygon(QPolygonF([QPointF(x,y) for y,x in points]))
            if self.hover is not None and self.tool=='outline' and self.drag is None:
                weights=bend_weights(self.points,self.hover,self.reach)
                p.setPen(QPen(QColor('#dbfbff'),3/s))
                for i in np.flatnonzero(weights>.04):
                    a,b=self.points[i],self.points[(i+1)%len(weights)]
                    p.drawLine(QPointF(a[1],a[0]),QPointF(b[1],b[0]))
            if self.tool!='outline':
                overlay=np.zeros((*self.labels.shape,4),np.uint8)
                overlay[self.add]=[255,75,75,160];overlay[self.remove]=[70,220,140,140]
                img=QImage(overlay.data,overlay.shape[1],overlay.shape[0],overlay.strides[0],QImage.Format.Format_RGBA8888)
                p.drawImage(QRectF(-.5,-.5,img.width(),img.height()),img)
            return
        p.resetTransform()
        callouts=self.callouts()
        expected=(len(self.centers) if self.label_mode=='outside' else
                  int(self.label_mode=='selected' and self.selected in self.centers))
        missing=expected-len(callouts)
        if missing!=self._omitted:
            self._omitted=missing;self.labelsInListOnly.emit(missing)
        if self.label_mode!='centered':
            p.setFont(self.callout_font())
            for n,mark in callouts.items():
                x,y,u,v=mark.leader
                a,b=QPointF(x,y),QPointF(u,v)
                p.setPen(QPen(QColor('#293332'),2.5));p.drawLine(a,b)
                p.setPen(QPen(QColor('#e8f8ef'),1));p.drawLine(a,b)
            for n,mark in callouts.items():
                x,y,u,v=mark.box;rect=QRectF(x,y,u-x,v-y);kind=self.statuses[n]
                p.setPen(QPen(QColor('#ffffff' if n==self.selected else '#aeb9b4'),1))
                p.setBrush(QColor(COLORS[kind]));p.drawRoundedRect(rect,3,3)
                p.setPen(QColor('#292216' if kind in ('warning','ready') else '#ffffff'))
                p.drawText(rect,Qt.AlignmentFlag.AlignCenter,self._chip_text[n])
            return
        for n,kind in self.statuses.items():
            if n not in self.centers:continue
            x,y=self.centers[n];label=MARKS[kind]+str(n)
            width=p.fontMetrics().horizontalAdvance(label)+10
            rect=QRectF(x*s+l-width/2,y*s+t-10,width,20)
            p.setPen(QPen(QColor('#fff' if n==self.selected else '#282b30'),1))
            p.setBrush(QColor(COLORS[kind]));p.drawRoundedRect(rect,4,4)
            p.setPen(QColor('#292216' if kind in ('warning','ready') else 'white'))
            p.drawText(rect,Qt.AlignmentFlag.AlignCenter,label)

    def handle(self,pos):
        dist,center=nearest_edge(self.points,pos)
        if dist*self.geometry_map()[0]<=11:
            return 'bend',center
        path=QPainterPath();path.addPolygon(QPolygonF([QPointF(x,y) for y,x in self.points]))
        return ('move',None) if path.contains(QPointF(pos[1],pos[0])) else (None,None)

    def mousePressEvent(self,event):
        if self.image is None:return
        right=event.button()==Qt.MouseButton.RightButton
        if event.button()!=Qt.MouseButton.LeftButton and not (right and self.points is None):return
        pos=self.image_pos(event.position())
        if self.points is None:
            y,x=np.rint(pos).astype(int)
            n=int(self.labels[y,x]) if 0<=y<self.labels.shape[0] and 0<=x<self.labels.shape[1] else None
            if n not in self.statuses:
                px,py=event.position().x(),event.position().y()
                n=next((i for i,m in self.callouts().items() if m.box[0]<=px<=m.box[2] and m.box[1]<=py<=m.box[3]),None)
            if n is not None and n in self.statuses:
                self.selected=n;self.update()
                (self.actionsRequested if right else self.objectClicked).emit(n,event.globalPosition().toPoint())
            return
        mode,center=self.handle(pos) if self.tool=='outline' else ('brush',None)
        if mode is None:return
        # Geometry drags do not change the field-sized brush masks. Share them across
        # undo states, copying only when a brush is about to write into them.
        previous_add, previous_remove = self.add, self.remove
        if mode == 'brush':
            self.add, self.remove = self.add.copy(), self.remove.copy()
        self.drag=(mode,pos,self.points.copy(),previous_add,previous_remove,
                   bend_weights(self.points,center,self.reach)[:,None] if mode=='bend' else None)
        self.hover=None
        self.setCursor(Qt.CursorShape.ClosedHandCursor if mode!='brush' else Qt.CursorShape.CrossCursor)
        self.drag_to(pos)

    def drag_to(self,pos):
        mode,origin,base,a,b,weights=self.drag
        if mode=='brush':
            y,x=np.ogrid[:self.labels.shape[0],:self.labels.shape[1]]
            brush=(y-pos[0])**2+(x-pos[1])**2<=25
            self.add[brush]=self.tool=='add';self.remove[brush]=self.tool=='remove'
        else:
            delta=pos-origin
            if mode=='move':
                delta=np.clip(delta,-.5-base.min(axis=0),np.array(self.labels.shape)-.5-base.max(axis=0))
            self.points=base+delta*(1 if mode=='move' else weights)
        self.update()

    def mouseMoveEvent(self,event):
        if self.points is None:return
        pos=self.image_pos(event.position())
        if self.drag is not None:self.drag_to(pos);return
        mode,center=self.handle(pos) if self.tool=='outline' else ('brush',None)
        self.hover=center
        self.setCursor(Qt.CursorShape.OpenHandCursor if mode in ('move','bend') else Qt.CursorShape.CrossCursor)
        self.update()

    def mouseReleaseEvent(self,event):
        if self.drag is None:return
        self.drag_to(self.image_pos(event.position()))
        mode,origin,base,a,b,weights=self.drag;self.drag=None
        try:
            if mode!='brush':rasterize(self.points,self.labels.shape)
        except ValueError as exc:
            self.points=base;self.notice.emit(str(exc))
        else:
            if not (np.array_equal(base,self.points) and np.array_equal(a,self.add) and np.array_equal(b,self.remove)):
                self.history.append((base,a,b));self.history=self.history[-25:]
                if mode=='move' and not self.crop.contains(QPointF(self.points[:,1].mean(),self.points[:,0].mean())): self.fit_edit()
        self.unsetCursor();self.update();self.changed.emit()

    def undo_drag(self):
        if self.history:
            self.points,self.add,self.remove=self.history.pop();self.fit_edit();self.update();self.changed.emit()

    def keyPressEvent(self,event):
        key=event.text().upper()
        if self.points is None and self.selected is not None and not event.modifiers() and key in ('C','V','X') and not event.isAutoRepeat():
            self.shortcut.emit(self.selected,key);event.accept();return
        super().keyPressEvent(event)
