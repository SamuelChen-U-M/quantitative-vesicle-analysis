"""Qt display for Step 6. Matplotlib owns inches; Qt owns logical pixels.

A QtAgg resize event can change the figure's inch size. Using it as the zoom
control's widget fed those changes back into the next zoom at high display DPI.
Here an independent Agg canvas draws the original figure whenever more detail
is needed. Qt paints that image into the exact destination rectangle.
"""
import math
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PyQt6.QtCore import QEvent, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtWidgets import QWidget


MAX_RENDER_PIXELS = 8_000_000     # 32 MB RGBA per frame before copies
MAX_RENDER_SIDE = 8192
MAX_WIDGET_SIDE = 16384           # scrolling extent in logical pixels


def render_dpi(inches, logical_size, device_ratio):
    w,h = map(float,inches)
    if not all(math.isfinite(x) and x>0 for x in (w,h,device_ratio)):
        raise ValueError("The preview needs a finite, positive figure size.")
    desired = min(logical_size[0]/w, logical_size[1]/h)*device_ratio
    return min(desired, MAX_RENDER_SIDE/max(w,h), math.sqrt(MAX_RENDER_PIXELS/w/h))


class PlotPreviewCanvas(QWidget):
    renderFailed = pyqtSignal(str)

    def __init__(self, figure, parent=None, *, fluid=False):
        super().__init__(parent)
        self.figure=figure
        self._fluid=fluid  # the combine wizard has a resizable plot, without zoom
        self._agg=FigureCanvasAgg(figure)
        self._image=QImage()
        self._message="Select measurement data to preview a plot."
        self._dirty=False
        self._render_timer=QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.timeout.connect(self.render_now)
        if not fluid:
            self.setToolTip("Ctrl + mouse wheel to zoom. Fit shows the complete figure.")

    def content_changed(self):
        self._message=""
        self._image=QImage()  # never show another target or dataset as the current preview
        self.request_render()

    def show_message(self, message):
        self._message=str(message) or "The preview could not be drawn."
        self._dirty=False
        self._render_timer.stop()
        self._image=QImage()
        self.update()

    def request_render(self):
        if self._message:
            return
        self._dirty=True
        if self.isVisible():
            self._render_timer.start(35)
        self.update()

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self.request_render()

    def event(self,event):
        result=super().event(event)
        if (event.type()==getattr(QEvent.Type,"DevicePixelRatioChange",None)
                and hasattr(self,"_render_timer")):
            self.request_render()
        return result

    def showEvent(self,event):
        super().showEvent(event)
        if self._dirty:
            self.request_render()

    def hideEvent(self,event):
        self._render_timer.stop()
        super().hideEvent(event)

    def render_now(self):
        """Never let a bad artist or invalid text escape a Qt paint/timer callback."""
        self._render_timer.stop()
        if not self._dirty or self._message or not self.isVisible():
            return
        self._dirty=False
        original_dpi=self.figure.dpi
        try:
            if self._fluid:
                self.figure.set_size_inches(self.width()/100.,self.height()/100.,forward=False)
            dpi=render_dpi(self.figure.get_size_inches(),(self.width(),self.height()),self.devicePixelRatioF())
            self.figure.set_dpi(dpi)
            self._agg.draw()
            buf=self._agg.buffer_rgba()
            h,w=buf.shape[:2]
            if min(w,h)<1:
                raise ValueError("The figure is too narrow or tall to preview at this size.")
            # The renderer reuses its memory. Qt owns this copy and can repaint
            # it safely while another zoom, DPI change or figure edit is pending.
            frame=QImage(buf,w,h,buf.strides[0],QImage.Format.Format_RGBA8888).copy()
            if frame.isNull():
                raise MemoryError("Not enough memory for the preview. Try a smaller figure.")
            self._image=frame
        except Exception as exc:
            self.show_message(str(exc))
            self.renderFailed.emit(self._message)
        finally:
            self.figure.set_dpi(original_dpi)
        self.update()

    def paintEvent(self,event):
        painter=QPainter(self)
        try:
            painter.fillRect(self.rect(),QColor("white"))
            if not self._image.isNull():
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                # At 800% the widget can be much larger than its viewport.
                # Ask Qt to scale just the exposed portion, not the entire page.
                dest=QRectF(event.rect())
                sx=self._image.width()/self.width()
                sy=self._image.height()/self.height()
                src=QRectF(dest.x()*sx,dest.y()*sy,dest.width()*sx,dest.height()*sy)
                painter.drawImage(dest,self._image,src)
            elif self._message:
                painter.setPen(QColor("#773d3d"))
                painter.drawText(self.rect().adjusted(8,6,-8,-6),
                                 Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,self._message)
        finally:
            painter.end()

