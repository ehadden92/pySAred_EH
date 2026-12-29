"""Geometry controls and summary compatibility."""
import numpy as np
import pytest
from test_pysared_v160 import m, app, window, bind, make_legacy
from test_aggregation import aggregate
from test_vertical_paths import SHAPES
from test_file_beam import vertical

def test_sample_panel_and_defaults(app):
    main=m.GUI();aggregate=m.AggregationWindow()
    try:
        for w in (main,aggregate):
            box=w.comboBox_footprintCoverage
            assert box.currentData()==m._FOOTPRINT_PATHS
            assert w.comboBox_footprintNormalization.currentData()=='conditional'
            assert [box.itemText(i) for i in range(box.count()) if not box.view().isRowHidden(i)]==['Full sample width','Two-slit vertical profile']
            for model in (m._FOOTPRINT_FINITE,m._FOOTPRINT_AUTO):
                assert not box.model().item(box.findData(model)).isEnabled()
            assert w.lineEdit_sampleDy.parentWidget() is w.groupBox_sampleLen
            assert not hasattr(w,'label_shapeAssumptions')
            w.show()
            check_defaults(w)
            for index in (1,2):
                w.lineEdit_sampleLen.setText(str(70+index))
                w.comboBox_sampleShape.setCurrentIndex(index)
                w.resize(900,600)
                app.processEvents()
                assert w.lineEdit_sampleDy.text()==str(70+index)
                assert w.lineEdit_sampleDy.geometry().top()>w.comboBox_sampleShape.geometry().bottom()
                assert not w.lineEdit_sampleDy.visibleRegion().isEmpty()
                assert w.label_sampleDy.text()=='Transverse dim D_y (mm)'
                w.lineEdit_sampleDy.setText('24')
                assert w.label_sampleDy.text()=='Transverse dim D_y (mm)'
    finally:
        for w in (main,aggregate):w.close();w.deleteLater()

@pytest.mark.parametrize('bad',['0','-1','500.01','NaN','inf','','abc'])
def test_reject_dy(window,bad):
    window.comboBox_sampleShape.setCurrentIndex(2)
    window.lineEdit_sampleDy.setText('500')
    window.lineEdit_sampleDy.editingFinished.emit()
    assert window._read_footprint_settings()['sample_transverse_size_mm']==500
    window.lineEdit_sampleDy.setText(bad)
    if bad:
        with pytest.raises(ValueError):window._read_footprint_settings()
    window.lineEdit_sampleDy.editingFinished.emit()
    assert window.lineEdit_sampleDy.text()=='500'

@pytest.mark.parametrize('index',[1,2])
def test_dimension_change_recomputes_response(window,index,monkeypatch):
    box=window.comboBox_footprintCoverage
    box.setCurrentIndex(box.findData(m._FOOTPRINT_PATHS))
    window.lineEdit_sampleLen.setText('80')
    window.comboBox_sampleShape.setCurrentIndex(index)
    updates=[]
    def compute():
        s=window._read_footprint_settings()
        s.update(footprint=True,shape=SHAPES[index],sample_length=80.,l1=2.,l2=1.)
        geo=dict(available=True,transverse_width_mm=[32.],transverse_plateau_width_mm=[4.])
        updates.append(m._footprint_predictions([.5],[1.],[.5],s,geo)[0])
    monkeypatch.setattr(window,'f_SFM_reflectivityPreview_load',compute)
    for dy in (80,21):
        window.lineEdit_sampleDy.setText(str(dy))
        window.lineEdit_sampleDy.editingFinished.emit()
        assert np.isfinite(updates[-1]) and 0 <= updates[-1] <= 1
    assert len(updates)==2 and not np.isclose(*updates)
    box.setCurrentIndex(box.findData(m._FOOTPRINT_LEGACY))
    full=updates[-1]
    window.lineEdit_sampleDy.setText('40')
    window.lineEdit_sampleDy.editingFinished.emit()
    assert updates[-1]==full
    assert window._read_footprint_settings()['sample_transverse_size_mm']==40

@pytest.mark.parametrize('mode',[m._FOOTPRINT_PATHS,m._FOOTPRINT_LEGACY])
def test_unequal_diamond_roundtrip(window,tmp_path,mode):
    p=vertical(make_legacy(tmp_path/'sample.h5'),2.,10.)
    bind(window,p)
    box=window.comboBox_footprintCoverage
    box.setCurrentIndex(box.findData(mode))
    window.lineEdit_sampleLen.setText('77')
    window.comboBox_sampleShape.setCurrentIndex(2)
    window.lineEdit_sampleDy.setText('31')
    window.checkBox_reductions_overilluminationCorr.setChecked(True)
    r=window._compute_scan_reduction(str(p),window._read_reduction_settings(True))[0]
    dst=window._export_result(str(tmp_path/'sample.dat'),r)
    summary=tmp_path/'sample_summary.txt'
    window._write_quantitative_summary(str(summary),[r],[dst])
    window.comboBox_sampleShape.setCurrentIndex(0)
    again=window.load_reduction_summary(str(p),str(summary))[0]
    assert again['metadata']['reproduction']['verified']
    assert float(window.lineEdit_sampleDy.text())==31
    assert np.array_equal(again['footprint'],r['footprint'],equal_nan=True)

def check_defaults(w):
    assert w.comboBox_footprintCoverage.currentText()=='Two-slit vertical profile'
    assert w.comboBox_footprintNormalization.currentText()=='Within transverse sample span'
    for single in (True,False):
        settings=w._read_reduction_settings(single)
        assert settings['footprint_coverage']==m._FOOTPRINT_PATHS
        assert settings['footprint_normalization']=='conditional'

def test_new_reduction_defaults(window,app,tmp_path):
    window.f_button_clear()  # Fixture deliberately selects the historic v160 profile.
    window.show()
    app.processEvents()
    check_defaults(window)
    bind(window,vertical(make_legacy(tmp_path/'sample.h5'),2.,10.))
    check_defaults(window)
    for reset in (window.f_button_clear,window._forget_loaded_summary):
        for box,key in ((window.comboBox_footprintNormalization,'full_beam'),
                        (window.comboBox_footprintCoverage,m._FOOTPRINT_LEGACY)):
            box.setCurrentIndex(box.findData(key))
            assert box.currentData()==key
        reset()
        app.processEvents()
        check_defaults(window)
