"""Tests for fixed instrument inputs, the native save browser and safe views."""
import importlib,json
from pathlib import Path
import numpy as np
import pytest
from test_pysared_v160 import m,app,window,make_legacy,make_current_nomad,bind,dispose_window


def test_fresh_reduction_uses_recorded_slits_and_fixed_detector(window,tmp_path):
    p=make_current_nomad(tmp_path/'00095.nxs');bind(window,p)
    for edit,value in [(window.lineEdit_instrument_s1Override,'9'),(window.lineEdit_instrument_s2Override,'8'),(window.lineEdit_instrument_detectorWidth,'800'),(window.lineEdit_instrument_detectorOffset,'7')]:
        edit.setText(value)
        assert edit.isHidden() and edit.isReadOnly()
    window.lineEdit_instrument_offsetFull.setText('.03')
    settings=window._read_reduction_settings(True)
    assert settings['s1_override'] is None and settings['s2_override'] is None
    assert settings['detector_active_width_mm']==m._DETECTOR_ACTIVE_WIDTH_MM==300
    assert settings['detector_2theta_offset_deg']==.06
    window.f_SFM_reflectivityPreview_load();r=window._sfm_results[0]
    assert window._sfm_valid
    import h5py
    with h5py.File(p) as f:
        sv=f['entry0/data_scan/scanned_variables'];names=[x.decode() for x in sv['variables_names/name'][...]]
        raw=r['raw_frame_indices'];data=sv['data'][...]
        # The retained reader cleans slit values to eight decimal places.
        assert np.allclose(r['s1'],data[names.index('s1h'),raw],rtol=0,atol=5.1e-9)
        assert np.allclose(r['s2'],data[names.index('s2h'),raw],rtol=0,atol=5.1e-9)


def test_summary_retains_old_instrument_values_then_forget_restores_file(window,tmp_path):
    p=make_legacy(tmp_path/'00096.h5');bind(window,p)
    settings=dict(window._read_reduction_settings(True),version='1.4.1',s1_override=.6,s2_override=.3,detector_active_width_mm=320.,detector_2theta_offset_deg=.015)
    r=window._compute_scan_reduction(str(p),settings,True,'')[0]
    out=tmp_path/'old.dat';window._export_result(str(out),r)
    summary=tmp_path/'old_summary.txt';window._write_quantitative_summary(str(summary),[r],[str(out)])
    clone=m.GUI()
    try:
        replay=clone.load_reduction_summary(str(p),str(summary))[0]
        assert replay['metadata']['reproduction']['verified']
        actual=clone._read_reduction_settings(True)
        assert actual['s1_override']==.6 and actual['s2_override']==.3
        assert actual['detector_active_width_mm']==320 and actual['detector_2theta_offset_deg']==.015
        assert np.array_equal(r['y'],replay['y']) and np.array_equal(r['sigma_q'],replay['sigma_q'])
        clone._forget_loaded_summary()
        actual=clone._read_reduction_settings(True)
        assert actual['s1_override'] is None and actual['s2_override'] is None
        assert actual['detector_active_width_mm']==300 and actual['detector_2theta_offset_deg']==2*actual['offset']
    finally:dispose_window(clone)


def test_theta_choice_only_enabled_for_mesh_and_switching_is_safe(window,tmp_path,app):
    p=make_legacy(tmp_path/'00097.h5');bind(window,p);window.f_SFM_reflectivityPreview_load()
    combo=window.comboBox_SFM_2Dmap_axes;item=combo.model().item(combo.findText('Pixel vs. Theta'))
    assert not item.isEnabled()
    # Even a direct programmatic selection cannot reach the removed Qt renderer.
    combo.setCurrentText('Pixel vs. Theta');window.f_SFM_2Dmap_draw()
    assert combo.currentText()=='Pixel vs. Point' and window._sfm_map_last is not None
    window.comboBox_2D_renderer.setCurrentIndex(1);assert item.isEnabled()
    combo.setCurrentText('Pixel vs. Theta');app.processEvents()
    assert window._mesh_state is not None
    before=window._sfm_results[0]['y'].copy()
    window.comboBox_2D_renderer.setCurrentIndex(0);app.processEvents()
    assert combo.currentText()=='Pixel vs. Point' and not item.isEnabled()
    assert window._mesh_state is None and np.array_equal(before,window._sfm_results[0]['y'])
    assert 'pg.PColorMeshItem' not in Path(m.__file__).read_text()


def test_old_existing_theta_summary_migrates_to_mesh(window,tmp_path):
    p=make_legacy(tmp_path/'00098.h5');bind(window,p)
    window.comboBox_2D_renderer.setCurrentIndex(1);window.comboBox_SFM_2Dmap_axes.setCurrentText('Pixel vs. Theta')
    window.lineEdit_saveAt.setText(str(tmp_path/'out'));window.f_button_reduceSFM()
    summary=next((tmp_path/'out').glob('*_summary.txt'));recipe=(m._read_aggregate_recipe(summary) or m._read_reduction_recipe(summary))
    recipe['application_version']='1.4.1';recipe['display']['renderer']='Existing view'
    recipe['recipe_sha256']=m._recipe_checksum(recipe);summary.write_text(json.dumps(recipe))
    clone=m.GUI()
    try:
        r=clone.load_reduction_summary(str(p),str(summary))[0]
        assert r['metadata']['reproduction']['verified']
        assert clone.comboBox_2D_renderer.currentIndex()==1 and clone.comboBox_SFM_2Dmap_axes.currentText()=='Pixel vs. Theta'
        assert clone._mesh_state is not None and 'moved to Mesh' in clone.statusbar.currentMessage()
    finally:dispose_window(clone)


def test_detector_first_show_and_reset_fit_image_not_hidden_profile(window,tmp_path,app):
    p=make_legacy(tmp_path/'00099.h5');bind(window,p)
    window.tabWidget_SFM.setCurrentWidget(window.tab_2Dmap)
    window.f_SFM_detectorImage_draw();app.processEvents()
    assert window._detector_fit_pending
    image=window.graphicsView_SFM_detectorImage.getView().getViewBox()
    profile=window.graphicsView_SFM_detectorImage_roi.getViewBox()
    profile.setRange(xRange=(-1e6,1e6),yRange=(-1e5,1e5),padding=0)
    window.resize(1440,1000);window.show();window.tabWidget_SFM.setCurrentWidget(window.tab_SFM_detectorImage)
    app.processEvents();app.processEvents()
    def fitted():
        ranges=image.viewRange();occupancy=max(64/np.ptp(ranges[0]),32/np.ptp(ranges[1]))
        assert occupancy>.85 and max(abs(v) for pair in ranges for v in pair)<1000
        assert image.linkedView(m.pg.ViewBox.XAxis) is None
    fitted();assert not window._detector_fit_pending
    image.setRange(xRange=(-1e6,1e6),yRange=(-1e6,1e6),padding=0)
    window.pushButton_detector_reset.click();app.processEvents();app.processEvents();fitted()
    window.pushButton_SFM_detectorImage_showIntegratedRoi.click();app.processEvents()
    assert profile.linkedView(m.pg.ViewBox.XAxis) is None
    before=np.asarray(image.viewRange());profile.setXRange(-1e8,1e8,padding=0)
    assert np.allclose(image.viewRange(),before)


@pytest.mark.parametrize('kind',['image','csv','svg'])
def test_right_click_export_uses_native_picker_and_writes_valid_file(window,tmp_path,monkeypatch,app,kind):
    from pyqtgraph.exporters import ImageExporter,CSVExporter,SVGExporter
    p=make_legacy(tmp_path/'00100.h5');bind(window,p);window.f_SFM_reflectivityPreview_load()
    window.show();window.tabWidget_SFM.setCurrentWidget(window.tab_SFM_reflectivityPreview);app.processEvents()
    plot=window.graphicsView_SFM_reflectivityPreview.getPlotItem()
    cls,extension,selected={'image':(ImageExporter,'png','PNG (*.png)'),'csv':(CSVExporter,'csv','CSV (*.csv)'),'svg':(SVGExporter,'svg','SVG (*.svg)')}[kind]
    module=importlib.import_module('pyqtgraph.exporters.Exporter');module.LastExportDirectory=str(tmp_path)
    calls=[]
    def choose(*args,**kwargs):
        calls.append((args,kwargs));return str(tmp_path/('export_'+kind)),selected
    monkeypatch.setattr(m.QtWidgets.QFileDialog,'getSaveFileName',choose)
    exporter=cls(plot)
    if kind=='image':exporter.parameters()['width']=320
    exporter.export()
    path=tmp_path/('export_'+kind+'.'+extension)
    assert path.is_file() and path.stat().st_size>30
    assert len(calls)==1 and calls[0][0][2]==str(tmp_path)
    assert 'DontUseNativeDialog' not in str(calls[0][1])
    if kind=='image':assert path.read_bytes().startswith(b'\x89PNG')
    elif kind=='svg':assert '<svg' in path.read_text()
    else:assert 'x' in path.read_text().splitlines()[0]
    assert module.LastExportDirectory==str(tmp_path)


def test_cancelled_native_export_keeps_directory_and_passes_options(window,tmp_path,monkeypatch):
    from pyqtgraph.exporters import ImageExporter
    module=importlib.import_module('pyqtgraph.exporters.Exporter');module.LastExportDirectory=str(tmp_path)
    exporter=ImageExporter(window.graphicsView_SFM_reflectivityPreview.getPlotItem());calls=[]
    monkeypatch.setattr(m.QtWidgets.QFileDialog,'getSaveFileName',lambda *a,**k:('',''))
    monkeypatch.setattr(exporter,'export',lambda **k:calls.append(k))
    exporter.fileSaveDialog(filter=['PNG (*.png)'],opts={'copy':False})
    assert calls==[] and module.LastExportDirectory==str(tmp_path)
    monkeypatch.setattr(m.QtWidgets.QFileDialog,'getSaveFileName',lambda *a,**k:(str(tmp_path/'next'),'PNG (*.png)'))
    exporter.fileSaveDialog(filter=['PNG (*.png)'],opts={'copy':False})
    assert calls==[{'fileName':str(tmp_path/'next.png'),'copy':False}]
