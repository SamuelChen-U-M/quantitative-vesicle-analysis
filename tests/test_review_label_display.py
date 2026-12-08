import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.ndimage import binary_dilation
from PyQt6.QtCore import QPoint,Qt
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from validation.v6_3_8.crowded_field import publish_synthetic,open_review
from vesicle_review_canvas import FieldCanvas
from vesicle_image_review_gui import ObjectMenu


def inventory(root):
    return {p.relative_to(root):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}


def capture(widget):
    image=widget.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
    ptr=image.bits();ptr.setsize(image.sizeInBytes())
    arr=np.frombuffer(ptr,np.uint8).reshape(image.height(),image.bytesPerLine())
    return arr[:,:image.width()*3].reshape(image.height(),image.width(),3).copy()


def membrane_pixels(canvas,shape):
    """All drawn mask pixels plus a one-image-pixel guard, independent of callout placement."""
    s,l,t=canvas.geometry_map();dpr=canvas.devicePixelRatioF()
    h,w=shape[:2];rows,cols=canvas.labels.shape
    x=np.floor(((np.arange(w)+.5)/dpr-l)/s+.5).astype(int)
    y=np.floor(((np.arange(h)+.5)/dpr-t)/s+.5).astype(int)
    included=(y[:,None]>=0)&(y[:,None]<rows)&(x[None,:]>=0)&(x[None,:]<cols)
    dilated=binary_dilation(canvas.labels>0)
    return included & dilated[np.clip(y,0,rows-1)[:,None],np.clip(x,0,cols-1)[None,:]]


class ReviewLabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temp.name)
        cls.reviewed=publish_synthetic(cls.root)
        cls.start_files=inventory(cls.root)

    @classmethod
    def tearDownClass(cls):
        try:
            if inventory(cls.root)!=cls.start_files:
                raise AssertionError('Display controls changed a synthetic input, published result, or Step 5 draft.')
        finally:cls.temp.cleanup()

    def setUp(self):
        self.tab=open_review(self.root,self.reviewed)
        self.view=self.tab.image_review
        self.cv=self.view.canvas
        self.app.processEvents()

    def tearDown(self):
        self.tab.close();self.tab.deleteLater()

    def set_mode(self,mode):
        self.view.label_mode.setCurrentIndex(self.view.label_mode.findData(mode))

    def click_id(self,n,button=Qt.MouseButton.LeftButton):
        s,l,t=self.cv.geometry_map();x,y=self.cv.centers[n]
        QTest.mouseClick(self.cv,button,pos=QPoint(round(l+x*s),round(t+y*s)))

    def test_rendered_membranes_clear_in_both_outside_modes(self):
        c,v=self.cv,self.view
        self.assertEqual(v.label_mode.currentText(),'Selected only')
        self.assertEqual(len(c.statuses),38)
        self.assertEqual(c.callouts(),{})
        self.click_id(15)
        self.assertEqual(set(c.callouts()),{15})
        start=copy.deepcopy(v.session.data)
        for raw in (False,True):
            v.raw.setChecked(raw);self.set_mode('hidden')
            unlabelled=capture(c)
            if not raw:overlay=unlabelled
            else:self.assertFalse(np.array_equal(overlay,unlabelled))
            protected=membrane_pixels(c,unlabelled.shape)
            for mode in ('selected','outside'):
                self.set_mode(mode)
                for size in ('small','standard'):
                    v.label_size.setCurrentIndex(v.label_size.findData(size))
                    actual=capture(c)
                    self.assertEqual(len(c.callouts()),38 if mode=='outside' else 1)
                    self.assertFalse(np.array_equal(unlabelled,actual))
                    np.testing.assert_array_equal(actual[protected],unlabelled[protected])
            self.set_mode('centered')
            self.assertFalse(np.array_equal(capture(c)[protected],unlabelled[protected]))
        self.assertEqual(start,v.session.data)
        self.assertFalse(v.session.dirty)

    def test_click_picker_keyboard_and_session_lifetime(self):
        c,v=self.cv,self.view
        with patch.object(ObjectMenu,'exec',return_value=None) as popup:
            self.click_id(15)
            self.assertEqual(v.objects.currentData(),15);popup.assert_not_called()
            self.set_mode('outside')
            left,top,right,bottom=c.callouts()[17].box
            QTest.mouseClick(c,Qt.MouseButton.LeftButton,pos=QPoint(round((left+right)/2),round((top+bottom)/2)))
            self.assertEqual(v.objects.currentData(),17);popup.assert_not_called()
            self.set_mode('hidden')
            self.click_id(12);self.assertEqual(c.selected,12);self.assertFalse(c.callouts())
            v.objects.activated.emit(v.objects.findData(19));self.assertIn('excluded',v.objects.currentText())
            self.assertEqual(c.selected,19)
            v.actions.click();self.click_id(17,Qt.MouseButton.RightButton)
            self.assertEqual(popup.call_count,2);self.assertEqual(c.selected,17)
            with patch.object(v,'decision') as action:
                QTest.keyClick(c,Qt.Key.Key_X);action.assert_called_once_with(17,'exclude')
            self.set_mode('centered');self.click_id(12);self.assertEqual(popup.call_count,3)
        self.set_mode('outside');v.label_size.setCurrentIndex(1)
        v.navigate(1)
        self.assertIsNone(c.selected);self.assertIsNone(v.objects.currentData());self.assertFalse(v.actions.isEnabled())
        self.assertEqual((c.label_mode,c.label_size),('outside','standard'))
        self.tab.return_image_review();self.assertEqual((c.label_mode,c.label_size),('outside','standard'))
        for kind,expected in [('bead','centered'),('guv','centered'),('super','selected')]:
            session=SimpleNamespace(directory=self.root/kind,dirty=False)
            with patch.object(self.tab.review_queue,'session',session),patch.object(self.tab,'review_settings',{'object_type':kind}), \
                 patch.object(v,'upgrade_suggestions'),patch.object(v,'reset_filter'):
                v.bind(self.view.groups.get(self.view.key,[]))
                self.assertEqual(c.label_mode,expected)

    def test_narrow_layout_and_no_space_fallback(self):
        c=FieldCanvas()
        c.resize(252,254)
        labels=self.cv.labels
        c.image_data(np.zeros((*labels.shape,3),np.uint8),labels,self.cv.statuses)
        c.selected=15
        c.set_label_display('hidden','small');base=capture(c);protected=membrane_pixels(c,base.shape)
        for size in ('small','standard'):
            c.set_label_display('outside',size);placed=c.callouts()
            self.assertIn(15,placed)
            for box in [item.box for item in placed.values()]:
                self.assertTrue(0<=box[0]<box[2]<=c.width() and 0<=box[1]<box[3]<=c.height())
            np.testing.assert_array_equal(capture(c)[protected],base[protected])
        # A field-filling segmented object leaves no safe space for a callout.
        mask=np.ones((252,252),np.int32)
        c.image_data(np.zeros((252,252,3),np.uint8),mask,{1:'ready'})
        c.selected=1;c.set_label_display('selected','standard')
        self.assertFalse(c.callouts());self.assertEqual(c.selected,1)
        c.close()

