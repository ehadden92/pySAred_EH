"""Frozen-application integration check on synthetic, nonuniform scan data."""
from pathlib import Path
import tempfile, json, traceback, time
import numpy as np
import h5py
import pySAred_EH as m


def require(condition, message):
    if not condition: raise RuntimeError(message)


def fixture(path):
    n=21; t=.1+np.r_[0,np.cumsum(np.linspace(.009,.025,n-1))]
    with h5py.File(path,'w') as f:
        e=f.create_group('S00001'); ins=e.create_group('instrument'); ins['name']=np.bytes_('SuperADAM')
        motors=ins.create_group('motors')
        for name,val in [('th',t),('tth',2*t),('s1hg',np.ones(n)),('s2hg',np.ones(n))]:motors.create_group(name)['value']=val
        scal=ins.create_group('scalers');counts=np.arange(n)*1000.+10000
        scal['SPEC_counter_mnemonics']=np.asarray(['mon0','m1','m2','m3','m4','sec'],dtype='S')
        scal['data']=np.column_stack([counts]*5+[np.linspace(1,2,n)])
        scal.create_group('roi')['roi']=[8,24,28,36]
        data=np.random.default_rng(42).poisson(1,(n,32,64)).astype(np.uint32);data[:,8:24,28:36]+=10
        ins.create_group('detectors').create_group('psd')['data']=data
    return t


def send_mouse(widget, kind, point, button, buttons):
    C=m.QtCore; G=m.QtGui
    p=C.QPointF(point); g=C.QPointF(widget.mapToGlobal(p.toPoint()))
    event=G.QMouseEvent(kind,p,g,button,buttons,C.Qt.KeyboardModifier.NoModifier)
    m.QtWidgets.QApplication.sendEvent(widget,event)
    m.QtWidgets.QApplication.processEvents()


def drag(widget, a, b):
    C=m.QtCore; left=C.Qt.MouseButton.LeftButton; none=C.Qt.MouseButton.NoButton
    send_mouse(widget,C.QEvent.Type.MouseButtonPress,a,left,left)
    for i in range(1,9):
        send_mouse(widget,C.QEvent.Type.MouseMove,a+(b-a)*i/8,none,left)
    send_mouse(widget,C.QEvent.Type.MouseButtonRelease,b,left,none)


def wait_events(ms=60):
    end=time.monotonic()+ms/1000
    while time.monotonic()<end:
        m.QtWidgets.QApplication.processEvents();time.sleep(.005)


def check(report):
    C=m.QtCore; W=m.QtWidgets
    report['qt_platform']=W.QApplication.instance().platformName()
    if __import__('sys').platform=='win32':require(report['qt_platform']=='windows','Expected native Windows Qt platform')
    for name in ('warning','critical','question','information'):
        setattr(W.QMessageBox,name,lambda *a,**kw:W.QMessageBox.Ok)
    w=m.GUI();w.show();wait_events()
    try:
        require(w.comboBox_curvature_convention.currentData()=='radians','Default curvature convention')
        require(w.panel_curvature_advanced.isHidden(),'Advanced controls must start collapsed')
        w.button_curvature_advanced.click();require(not w.panel_curvature_advanced.isHidden(),'Advanced controls unavailable');w.button_curvature_advanced.click()
        require(not w.checkBox_detector_background_roi.isChecked() and not w.checkBox_2D_background_roi.isChecked(),'Background overlays default')
        require(w.comboBox_2D_colormap.currentText()=='inferno','Default mesh colormap')
        require(w.horizontalSlider_SFM_detectorImage_index.minimumWidth()>=135,'Slider width')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'00085.h5';theta=fixture(path)
            combos=[w.comboBox_SFM_scan,w.comboBox_SFM_detectorImage_polarisation,w.comboBox_SFM_2Dmap_polarisation]
            blocks=[C.QSignalBlocker(v) for v in combos]
            w.tableWidget_scans.setRowCount(1)
            for i,v in enumerate([path.name,'',str(path),'']):w.tableWidget_scans.setItem(0,i,W.QTableWidgetItem(v))
            w.comboBox_SFM_scan.clear();w.comboBox_SFM_scan.addItem(path.name);w.SFM_FILE=str(path)
            for cb in combos[1:]:cb.clear();cb.addItem('uu')
            del blocks
            for widget,val in [(w.lineEdit_SFM_detectorImage_roiY_top,8),(w.lineEdit_SFM_detectorImage_roiY_bottom,24),(w.lineEdit_SFM_detectorImage_roiX_left,28),(w.lineEdit_SFM_detectorImage_roiX_right,36),(w.lineEdit_SFM_detectorImage_roi_bkgX_left,12),(w.lineEdit_SFM_detectorImage_roi_bkgX_right,20)]:
                with C.QSignalBlocker(widget):widget.setText(str(val))
            w.comboBox_footprintCoverage.setCurrentIndex(w.comboBox_footprintCoverage.findData(m._FOOTPRINT_LEGACY))
            w.lineEdit_instrument_sampleCurvature.setText('-.137');w.f_SFM_reflectivityPreview_load();w.f_SFM_2Dmap_draw()
            require(w._sfm_valid and w._sfm_map_last is not None,'Nonuniform grid preview: '+w.statusbar.currentMessage())
            old=w._sfm_results[0];selector=w.comboBox_curvature_convention;edit=w.lineEdit_instrument_sampleCurvature
            k=edit.exactValue();ref=w._curvature_conversion_reference();shear=float(ref*np.tan(k))
            for delta in (-120,120):
                event=m.QtGui.QWheelEvent(C.QPointF(8,8),C.QPointF(8,8),C.QPoint(),C.QPoint(0,delta),C.Qt.NoButton,C.Qt.NoModifier,C.Qt.NoScrollPhase,False)
                selector.setFocus();W.QApplication.sendEvent(selector,event);require(selector.currentIndex()==0,'Mouse wheel switched convention')
            for _ in range(3):
                selector.setCurrentIndex(1);require(w._sfm_valid and edit.exactValue()==shear and edit.text()==f'{shear:.6f}','Exact direct conversion')
                selector.setCurrentIndex(0);require(w._sfm_valid and edit.exactValue()==k and edit.text()==f'{k:.6f}','Exact radian round trip')
            selector.setCurrentIndex(1);require(w._sfm_valid,'Direct mode invalid')
            report['manual_convention_and_full_precision']='passed'
            direct=w._sfm_results[0]
            np.testing.assert_array_equal(old['mask'],direct['mask'])
            np.testing.assert_allclose(old['y'],direct['y'],rtol=1e-12,equal_nan=True)
            np.testing.assert_allclose(old['covariance'],direct['covariance'],rtol=1e-12,atol=1e-15)
            require(np.any(direct['mask']),'No exportable rows')
            output=Path(tmp)/'out';w.lineEdit_saveAt.setText(str(output));w.f_button_reduceSFM()
            summary=next(output.glob('*_summary.txt'));recipe=m._read_reduction_recipe(summary)
            require(recipe['channels'][0]['settings']['curvature_convention']=='angular','Summary convention')
            clone=m.GUI()
            try:
                replay=clone.load_reduction_summary(str(path),str(summary))[0]
                require(replay['metadata']['reproduction']['verified'],'Fresh summary replay')
                np.testing.assert_allclose(replay['y'],direct['y'],equal_nan=True)
            finally:clone.close();clone.deleteLater()
            report['nonuniform_native_rows']=len(theta);report['supported_rows']=int(direct['mask'].sum());report['both_conventions_and_replay']='passed'
            # Populate the measured-angle dropdown on a fully loaded scan.
            w.tabWidget_SFM.setCurrentWidget(w.tab_SFM_detectorImage)
            w.f_SFM_detectorImage_draw();wait_events()
            slider=w.horizontalSlider_SFM_detectorImage_index
            combo=w.comboBox_SFM_detectorImage_incidentAngle
            require(combo.count()==len(theta),'Native angle dropdown')
            slider.setValue(0);wait_events();option=W.QStyleOptionSlider();slider.initStyleOption(option)
            handle=slider.style().subControlRect(W.QStyle.ComplexControl.CC_Slider,option,W.QStyle.SubControl.SC_SliderHandle,slider)
            a=C.QPointF(handle.center());end=C.QPointF(slider.width()-handle.width()/2-1,a.y())
            drag(slider,a,end);wait_events(120)
            require(slider.value()==slider.maximum() and combo.currentIndex()==slider.maximum(),'Slider final position')
            require(w._detector_last_drawn_frame[-1]==slider.maximum(),'Final detector image not drawn')
            box=w.graphicsView_SFM_detectorImage.getView().getViewBox()
            count=lambda:sum(isinstance(i,m.pg.PlotCurveItem) for i in box.addedItems)
            require(count()==1,'Default signal overlay');w.checkBox_detector_background_roi.setChecked(True);require(count()==2,'Optional detector background')
            report['native_slider_and_detector_overlay']='passed'
            w.tabWidget_SFM.setCurrentWidget(w.tab_2Dmap);w.comboBox_2D_renderer.setCurrentIndex(1)
            for log in (False,True):
                w.comboBox_SFM_2Dmap_view_scale.setCurrentText('Log' if log else 'Lin');w.checkBox_2D_background_roi.setChecked(False);w.f_SFM_2Dmap_draw();wait_events()
                state=w._mesh_state;require(state is not None,'Mesh missing');require(len(state['axes'].get_legend().get_texts())==1,'Default map overlay')
                w.checkBox_2D_background_roi.setChecked(True);state=w._mesh_state;require(len(state['axes'].get_legend().get_texts())==2,'Optional map background')
                canvas=w._mesh_canvas;canvas.draw();wait_events();bbox=state['colorbar'].ax.bbox
                ratio=canvas.devicePixelRatioF();x=(bbox.x0+bbox.x1)/2/ratio
                yy=lambda f:canvas.height()-(bbox.y0+f*bbox.height)/ratio
                a,b=state['artist'].get_clim();drag(canvas,C.QPointF(x,yy(.12)),C.QPointF(x,yy(.24)));wait_events();aa,bb=state['artist'].get_clim()
                require(aa>a and np.isclose(bb,b),'Lower color limit drag');require(w._mesh_state is state,'Mesh unnecessarily rebuilt')
                a,b=aa,bb;drag(canvas,C.QPointF(x,yy(.74)),C.QPointF(x,yy(.85)));wait_events();aa,bb=state['artist'].get_clim()
                require(bb>b and np.isclose(aa,a),'Upper color limit drag')
                w.pushButton_2D_auto.click();require(not w.lineEdit_2D_vmin.text() and not w.lineEdit_2D_vmax.text(),'Reset color limits')
            np.testing.assert_array_equal(w._sfm_results[0]['y'],direct['y']);report['both_color_drags_log_linear_and_roi']='passed'
    finally:w.close();w.deleteLater();wait_events()


def run(path):
    report={}
    try:
        check(report);report['status']='passed';return 0
    except Exception:
        report['status']='failed';report['traceback']=traceback.format_exc();return 1
    finally:Path(path).write_text(json.dumps(report,indent=2),encoding='utf8')
