"""Exercise real Qt geometry, deferred draws, and export independence, not just zoom arithmetic."""
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PyQt6.QtCore import Qt,QPoint,QPointF,QCoreApplication,QEvent
from PyQt6.QtGui import QImage,QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication,QSplitter
import compute_ratio_summary as summary
from vesicle_analysis_gui import AnalysisSummaryTab
from vesicle_plot_preview import MAX_RENDER_PIXELS,MAX_RENDER_SIDE
from test_superplots import fixture


class Step6PreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])
        cls.tmp=tempfile.TemporaryDirectory()
        cls.path=Path(cls.tmp.name)
        values,cls.config=fixture()
        rows=[]
        for v in values:
            condition,time=v["condition"].split(summary.TIER_SEPARATOR)
            rows.append(dict(original_condition=condition,condition=condition,timepoint=time,
                        replicate=v["replicate"],image_file=v["image"]+".tif",signal_channel="561",ratio=v["value"]))
        summary.write_csv(cls.path/"data.csv",rows)
        cls.config.update(analysis=dict(metric="ratio",require_qc=False,signal_channel="561"),
                          preview_target="experiment_bars")
    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
    def setUp(self):
        self.t=t=AnalysisSummaryTab()
        t.resize(1370,850);t.auto_preview.setChecked(False);t.show()
        t.csv_dir_edit.setText(str(self.path));t.refresh_signal_channels("561");t.reload_hierarchy_data()
        t.apply_plot_config(self.config);t.update_preview()
        self.settle()
    def tearDown(self):
        self.t.close();self.t.deleteLater()
        QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)
    def settle(self):
        for _ in range(3):self.app.processEvents()
        self.t.canvas.render_now()
    def assert_fit(self):
        c=self.t.canvas;vp=self.t.preview_scroll.viewport()
        dx,dy=vp.width()-c.width(),vp.height()-c.height()
        self.assertGreaterEqual(min(dx,dy),0);self.assertLessEqual(min(dx,dy),5)
        self.assertLessEqual(abs(c.x()-dx/2),1)
        self.assertLessEqual(abs(c.y()-dy/2),1)
        self.assertEqual(self.t.preview_scroll.horizontalScrollBar().maximum(),0)
        self.assertEqual(self.t.preview_scroll.verticalScrollBar().maximum(),0)
        self.assertLessEqual(abs(c._image.width()-c.width()*c.devicePixelRatioF()),3)
    def test_fit_repeated_resizes_splitter_and_real_painted_pixels(self):
        t=self.t;c=t.canvas
        for target in ("bars","distribution","experiment_bars"):
            t.preview_target_combo.setCurrentIndex(t.preview_target_combo.findData(target))
            self.settle();self.assertTrue(t.preview_ready,t.preview_status.text())
            inches=t.figure.get_size_inches().copy()
            # Put markers in all four corners to detect the old quarter-surface
            # paint defect independently of reported widget/renderer sizes.
            for x in (.02,.93):
                for y in (.02,.93):
                    t.figure.add_artist(Rectangle((x,y),.05,.05,color="#c51a76",transform=t.figure.transFigure,zorder=500))
            c.content_changed()
            for action in (t.actual_size_button.click,t.fit_button.click,t.fit_button.click,t.zoom_in,t.zoom_out,t.fit_preview):
                action();self.settle()
                np.testing.assert_allclose(t.figure.get_size_inches(),inches,rtol=0,atol=1e-10)
                if t._zoom is None:self.assert_fit()
            shot=c.grab().toImage()
            for x in (.045,.955):
                for y in (.045,.955):
                    self.assertEqual(shot.pixelColor(int(x*shot.width()),int(y*shot.height())).name(),"#c51a76")
        splitter=t.findChild(QSplitter)
        before=c.width(),c.height()
        splitter.setSizes([615,700]);self.settle();self.assert_fit()
        self.assertNotEqual(before,(c.width(),c.height()))
        t.resize(1120,710);self.settle();self.assert_fit()
        event=QWheelEvent(QPointF(10,10),QPointF(10,10),QPoint(),QPoint(0,120),
                          Qt.MouseButton.NoButton,Qt.KeyboardModifier.ControlModifier,
                          Qt.ScrollPhase.ScrollUpdate,False)
        QApplication.sendEvent(c,event)
        self.assertIsNotNone(t._zoom);t.fit_preview();self.settle();self.assert_fit()

    def test_draw_failure_and_invalid_axis_recover_without_writing_data(self):
        t=self.t;c=t.canvas;before={p:p.read_bytes() for p in self.path.iterdir()}
        t.bar_display.texts["y_min"].setText("5");t.bar_display.texts["y_max"].setText("2");t.update_preview()
        self.assertFalse(t.preview_ready);self.assertTrue(c._image.isNull())
        t.bar_display.texts["y_min"].clear();t.bar_display.texts["y_max"].clear()
        t.update_preview()
        # This error happens in Agg on the Qt timer, AFTER plot construction.
        with patch.object(c._agg,"draw",side_effect=ValueError("invalid artist during deferred draw")):
            QTest.qWait(100)
            self.assertFalse(t.preview_ready)
            self.assertIn("invalid artist",t.preview_status.text())
            self.assertTrue(c._image.isNull())
            t.fit_button.click();c.grab()
        t.update_preview();self.settle()
        self.assertTrue(t.preview_ready);self.assertFalse(c._image.isNull());self.assert_fit()
        self.assertEqual(before,{p:p.read_bytes() for p in self.path.iterdir()})

    def test_high_zoom_budget_and_export_independence(self):
        t=self.t;c=t.canvas
        t.fig_width_spin.setValue(30);t.fig_height_spin.setValue(20);t.update_preview();t.set_zoom(8);self.settle()
        w,h=c._image.width(),c._image.height()
        self.assertTrue(t.preview_ready and w*h>0)
        self.assertLessEqual(w*h,MAX_RENDER_PIXELS);self.assertLessEqual(max(w,h),MAX_RENDER_SIDE)
        for bar in (t.preview_scroll.horizontalScrollBar(),t.preview_scroll.verticalScrollBar()):
            bar.setValue(bar.maximum())
        self.app.processEvents()
        self.assertFalse(t.preview_scroll.viewport().grab().isNull())
        t.fit_preview();self.settle();self.assert_fit()
        # Zoom has no part in the export renderer; raster dimensions follow inches x DPI.
        def draw(fig):
            fig.set_size_inches(4,3);fig.subplots().plot([0,1])
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/"export"
            summary._save_tiered_figure(draw,{"figure":{"dpi":200}},base,["png"])
            img=QImage(str(base.with_suffix(".png")));self.assertEqual((img.width(),img.height()),(800,600))
            huge=lambda fig:fig.set_size_inches(30,20)
            with patch.object(Figure,"savefig",side_effect=AssertionError("unsafe raster allocation")):
                with self.assertRaisesRegex(ValueError,"Reduce Export DPI"):
                    summary._save_tiered_figure(huge,{"figure":{"dpi":1200}},base,["png"])
            summary._save_tiered_figure(huge,{"figure":{"dpi":1200}},base,["svg"])
            self.assertTrue(base.with_suffix(".svg").is_file())

    def test_pending_redraw_after_hiding_and_deleting_tab(self):
        t=self.t;c=t.canvas
        c.content_changed();t.hide();QTest.qWait(75)
        self.assertTrue(c._dirty);self.assertFalse(c._render_timer.isActive())
        t.show();self.settle();self.assertFalse(c._dirty);self.assertFalse(c._image.isNull())
        # Destroy a second tab with both geometry and content callbacks queued.
        dying=AnalysisSummaryTab();dying.show()
        dying.canvas.content_changed();dying._preview_timer.start(5);dying.fit_preview();dying.deleteLater()
        QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)
        QTest.qWait(70);self.assertTrue(t.isVisible())

    def test_tick_density_uses_actual_axis_and_saved_config_reports_bad_structure(self):
        values,cfg=fixture()
        cfg["experiment_bars"]={"y_min":1e18,"y_max":1e18+128,"tick_step":1}
        fig=Figure();FigureCanvasAgg(fig)
        with patch("matplotlib.ticker.MultipleLocator",side_effect=AssertionError("unbounded tick array")):
            with self.assertRaisesRegex(ValueError,"tick interval"):
                summary.draw_experiment_bar_figure(fig,values,cfg,"ratio","above",1.4)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"settings.json"
            for bad in ([],{"plot_config_version":7,"tiers":[None]},
                        {"plot_config_version":7,"figure":"wide"}):
                path.write_text(json.dumps(bad),encoding="utf-8")
                with self.assertRaises(ValueError):
                    summary.load_plot_config(path)

