"""Measured-angle correction, both input conventions, and display controls."""
import numpy as np
import h5py
import pytest
from types import SimpleNamespace
from test_pysared_v160 import m,app,window,make_legacy,bind,dispose_window

def settings(k,ref=None,conv='radians',gap=None):
    return dict(curvature_algorithm=m._ANGULAR_CURVATURE,curvature_convention=conv,
        curvature=k if conv=='radians' else 0.,curvature_shear_deg_per_pixel=None if conv=='radians' else k,
        curvature_reference_step_deg=ref,curvature_max_gap_deg=gap)

@pytest.mark.parametrize('direction',[1,-1])
@pytest.mark.parametrize('k',[-.237,0.,.157])
def test_angle_interpolation_linear_truth_and_both_conventions(direction,k):
    t=direction*np.r_[.1,.111,.131,.148,.156,.177,.193,.2,.225,.23]
    ref=m._reference_angle_step(t);s=ref*np.tan(k)
    x=np.arange(4);xc=1.5
    p=500+250*(t[:,None]+s*(x-xc))
    outputs=[]
    for cfg in (settings(k),settings(s,conv='angular')):
        spec=m._angular_curvature_spec(cfg,t)
        r=m._reduce_count_profiles(p,(0,4),curvature=cfg['curvature'],theta=t,angular_spec=spec)
        expected=np.broadcast_to(500+250*t[:,None],p.shape)
        assert np.allclose(r['count_image'][r['validity']],expected[r['validity']],atol=2e-12)
        outputs.append(r)
    for field in ('rate','covariance','count_image'):
        np.testing.assert_array_equal(outputs[0][field],outputs[1][field])
    np.testing.assert_array_equal(outputs[0]['validity'],outputs[1]['validity'])

@pytest.mark.parametrize('monitor',[False,True])
def test_independent_derivative_covariance_with_background(monitor):
    t=np.array([.1,.109,.13,.142,.16,.18,.2]);n=len(t)
    rng=np.random.default_rng(42);p=rng.uniform(30,300,(n,4));e=rng.uniform(100,300,n);s=.0024
    spec=m._angular_curvature_spec(settings(s,conv='angular'),t)
    used=np.ones(n,bool)
    core=m._reduce_count_profiles(p,(2,4),(0,2),e,monitor,0,used,t,angular_spec=spec)
    keep=core['full_support']
    def function(counts,ex):
        total=np.zeros(n)
        for x in range(4):
            q=t-s*(x-2.5)
            total+=(1 if x>=2 else -1)*np.interp(q,t,counts[:,x]/ex)
        return total[keep]
    j=np.empty((keep.sum(),p.size));h=.001
    for i in range(p.size):
        delta=np.zeros_like(p);delta.flat[i]=h
        j[:,i]=(function(p+delta,e)-function(p-delta,e))/(2*h)
    cov=(j*p.ravel())@j.T
    if monitor:
        j=np.column_stack([(function(p,e+np.eye(n)[i]*h)-function(p,e-np.eye(n)[i]*h))/(2*h) for i in range(n)])
        cov+=(j*e)@j.T
    np.testing.assert_allclose(core['covariance'][np.ix_(keep,keep)],cov,rtol=2e-8,atol=1e-10)
    np.testing.assert_allclose(core['rate'][keep],function(p,e),rtol=1e-13)

def test_repeated_reversed_gap_no_cross_and_zero_identity():
    t=np.array([0.,.01,.02,.02,.03,.05,.04,.03,.1,.11])
    segments=m._angular_segments(t,breaks=[8],max_gap=.025)
    assert [g.tolist() for g in segments]==[[0,1,2],[3,4,5],[6,7],[8,9]]
    A,valid=m._angular_resampling_operator(t,.004,segments=segments)
    for g in segments:
        assert not np.any(A.toarray()[np.ix_(g,np.setdiff1d(np.arange(len(t)),g))])
    assert np.allclose(A.sum(axis=1).A.ravel(),valid)
    A,v=m._angular_resampling_operator(t,0,segments=segments)
    np.testing.assert_array_equal(A.toarray(),np.eye(len(t)));assert v.all()

def test_uniform_legacy_agreement_and_direct_override():
    t=np.arange(19)*.01;p=np.random.default_rng(10).poisson(70,(19,8))
    for k in (-.1,.075):
        old=m._reduce_count_profiles(p,(0,8),curvature=k,theta=t)
        new=m._reduce_count_profiles(p,(0,8),curvature=k,theta=t,angular_spec=m._angular_curvature_spec(settings(k),t))
        for key in ('rate','covariance','count_image'):np.testing.assert_allclose(old[key],new[key],rtol=1e-13,atol=1e-13)
        np.testing.assert_array_equal(old['validity'],new['validity'])
    assert m._angular_curvature_spec(settings(.1,.02),t)['angular_shear_deg_per_pixel']==.02*np.tan(.1)

def test_irregular_gui_convention_conversion_summary_and_replay(window,tmp_path):
    p=make_legacy(tmp_path/'00085.h5',n=20)
    with h5py.File(p,'r+') as f:
        t=.1+np.r_[0,np.cumsum(np.linspace(.009,.025,19))]
        f['S00001/instrument/motors/th/value'][...]=t;f['S00001/instrument/motors/tth/value'][...]=2*t
    bind(window,p)
    assert window.comboBox_curvature_convention.currentData()=='radians'
    window.lineEdit_instrument_sampleCurvature.setText('-.137')
    window.f_SFM_reflectivityPreview_load();window.f_SFM_2Dmap_draw()
    assert window._sfm_valid and window._sfm_map_last is not None,window.statusbar.currentMessage()
    old=window._sfm_results[0]
    window.comboBox_curvature_convention.setCurrentIndex(1)
    assert window._sfm_valid
    direct=window._sfm_results[0]
    np.testing.assert_allclose(old['y'],direct['y'],rtol=1e-13,equal_nan=True)
    np.testing.assert_allclose(old['covariance'],direct['covariance'],rtol=1e-13)
    window.lineEdit_saveAt.setText(str(tmp_path/'out'));window.f_button_reduceSFM()
    summary=next((tmp_path/'out').glob('*_summary.txt'));recipe=m._read_reduction_recipe(summary)
    assert recipe['channels'][0]['settings']['curvature_convention']=='angular'
    assert recipe['channels'][0]['angular_curvature']['algorithm']==m._ANGULAR_CURVATURE
    clone=m.GUI()
    try:
        result=clone.load_reduction_summary(str(p),str(summary))[0]
        assert result['metadata']['reproduction']['verified']
        np.testing.assert_allclose(result['y'],direct['y'],equal_nan=True)
    finally:dispose_window(clone)

@pytest.mark.parametrize('log',[False,True])
def test_gui_colour_drags_and_independent_overlays(window,tmp_path,app,log):
    p=make_legacy(tmp_path/'00086.h5');bind(window,p)
    assert window.horizontalSlider_SFM_detectorImage_index.minimumWidth()>=135
    assert window.comboBox_2D_colormap.currentText()=='inferno'
    assert window.checkBox_detector_rois.isChecked() and window.checkBox_2D_rois.isChecked()
    assert not window.checkBox_detector_background_roi.isChecked() and not window.checkBox_2D_background_roi.isChecked()
    window.f_SFM_reflectivityPreview_load();before=window._sfm_results[0]['y'].copy()
    window.f_SFM_detectorImage_draw();box=window.graphicsView_SFM_detectorImage.getView().getViewBox()
    assert len([i for i in box.addedItems if isinstance(i,m.pg.PlotCurveItem)])==1
    window.checkBox_detector_background_roi.setChecked(True)
    assert len([i for i in box.addedItems if isinstance(i,m.pg.PlotCurveItem)])==2
    window.comboBox_2D_renderer.setCurrentIndex(1)
    window.comboBox_SFM_2Dmap_view_scale.setCurrentText('Log' if log else 'Lin')
    window.f_SFM_2Dmap_draw();state=window._mesh_state;assert state
    assert len(state['axes'].get_legend().get_texts())==1
    window.checkBox_2D_background_roi.setChecked(True);state=window._mesh_state
    assert len(state['axes'].get_legend().get_texts())==2
    window._mesh_canvas.draw();bbox=state['colorbar'].ax.bbox
    a,b=state['artist'].get_clim();y=bbox.y0+.1*bbox.height
    window._mesh_color_press(SimpleNamespace(button=1,inaxes=state['colorbar'].ax,y=y))
    window._mesh_color_motion(SimpleNamespace(y=y+.1*bbox.height));window._mesh_color_release(None)
    aa,bb=state['artist'].get_clim();assert aa>a and bb==b or np.isclose(bb,b)
    assert aa>a and np.isclose(float(window.lineEdit_2D_vmin.text()),aa)
    assert window._mesh_state is state
    np.testing.assert_array_equal(before,window._sfm_results[0]['y'])
    window.pushButton_2D_auto.click();assert not window.lineEdit_2D_vmin.text() and not window.lineEdit_2D_vmax.text()

def test_failed_curvature_map_fallback_is_not_exportable(window,tmp_path):
    p=make_legacy(tmp_path/'00087.h5')
    with h5py.File(p,'r+') as f:
        f['S00001/instrument/motors/th/value'][...]=.1
    bind(window,p);window.lineEdit_instrument_sampleCurvature.setText('.1')
    window.f_SFM_reflectivityPreview_load();assert not window._sfm_valid
    window.f_SFM_2Dmap_draw();assert window._sfm_map_last is not None
    assert not window._sfm_valid and not window._sfm_results
    assert 'Uncorrected map only' in window.statusbar.currentMessage()


def test_converted_display_preserves_exact_values_and_wheel(window,tmp_path):
    p=make_legacy(tmp_path/'00088.h5',n=20)
    with h5py.File(p,'r+') as f:
        t=.1+np.r_[0,np.cumsum(np.resize([.010,.011],19))]
        f['S00001/instrument/motors/th/value'][...]=t;f['S00001/instrument/motors/tth/value'][...]=2*t
    bind(window,p);w=window;edit=w.lineEdit_instrument_sampleCurvature;combo=w.comboBox_curvature_convention
    assert w.panel_curvature_advanced.isHidden() and not hasattr(w,'label_curvature_resolved')
    w.button_curvature_advanced.click();assert not w.panel_curvature_advanced.isHidden()
    w.button_curvature_advanced.click();assert w.panel_curvature_advanced.isHidden()
    ref=.01051234567890123;k=-.13712345678901234
    w.lineEdit_curvature_reference.setExactValue(ref,3);w.lineEdit_curvature_gap.setText('.03')
    edit.setText(repr(k));w.f_SFM_reflectivityPreview_load();assert w._sfm_valid
    orig=w._sfm_results[0];shear=float(ref*np.tan(k))
    for i in range(6):
        combo.setCurrentIndex(1);assert edit.text()==f'{shear:.6f}'
        cfg=w._read_reduction_settings(True);assert cfg['curvature_shear_deg_per_pixel']==shear and cfg['curvature_reference_step_deg']==ref
        np.testing.assert_array_equal(w._sfm_results[0]['y'],orig['y']);np.testing.assert_array_equal(w._sfm_results[0]['covariance'],orig['covariance'])
        combo.setCurrentIndex(0);assert edit.text()==f'{k:.6f}' and w._read_reduction_settings(True)['curvature']==k
    # Deliver actual wheel events with either focus state; they must never switch.
    for delta in (-120,120):
        e=m.QtGui.QWheelEvent(m.QtCore.QPointF(8,8),m.QtCore.QPointF(8,8),m.QtCore.QPoint(),m.QtCore.QPoint(0,delta),m.QtCore.Qt.NoButton,m.QtCore.Qt.NoModifier,m.QtCore.Qt.NoScrollPhase,False)
        combo.setFocus();m.QtWidgets.QApplication.sendEvent(combo,e);assert combo.currentIndex()==0 and not e.isAccepted()
    combo.setCurrentIndex(1);snap=w._snapshot_recipe_ui();edit.setText('0');w._restore_recipe_ui(snap)
    assert w._read_reduction_settings(True)['curvature_shear_deg_per_pixel']==shear
    assert w._read_reduction_settings(True)['curvature_reference_step_deg']==ref
    w.lineEdit_saveAt.setText(str(tmp_path/'out'));w.f_button_reduceSFM();summary=next((tmp_path/'out').glob('*_summary.txt'));recipe=m._read_reduction_recipe(summary)
    cfg=recipe['channels'][0]['settings'];assert cfg['curvature_shear_deg_per_pixel']==shear and cfg['curvature_reference_step_deg']==ref and cfg['curvature_max_gap_deg']==.03
    clone=m.GUI()
    try:
        r=clone.load_reduction_summary(str(p),str(summary))[0];assert r['metadata']['reproduction']['verified']
        assert clone.lineEdit_instrument_sampleCurvature.text()==f'{shear:.6f}' and clone.lineEdit_curvature_reference.text()==f'{ref:.3f}'
        assert clone._read_reduction_settings(True)['curvature_shear_deg_per_pixel']==shear
        assert clone._read_reduction_settings(True)['curvature_reference_step_deg']==ref
        assert 'custom values active' in clone.button_curvature_advanced.text()
    finally:dispose_window(clone)
    # Deliberately editing the displayed value makes the new typed value authoritative.
    edit.setText(edit.text());assert w._read_reduction_settings(True)['curvature_shear_deg_per_pixel']==float(edit.text())


def test_tiny_nonzero_conversion_and_user_edit(window,tmp_path):
    p=make_legacy(tmp_path/'00089.h5',n=20);bind(window,p)
    edit=window.lineEdit_instrument_sampleCurvature;combo=window.comboBox_curvature_convention
    window.lineEdit_curvature_reference.setExactValue(.000123456789,3)
    edit.setText('0.000123456789');window.f_SFM_reflectivityPreview_load();combo.setCurrentIndex(1)
    assert edit.text()=='0.000000' and window._read_reduction_settings(True)['curvature_shear_deg_per_pixel']!=0
    combo.setCurrentIndex(0);assert edit.exactValue()==.000123456789
    combo.setCurrentIndex(1);edit.setText('0.000000');assert window._read_reduction_settings(True)['curvature_shear_deg_per_pixel']==0


def test_automatic_reference_display_is_not_rounded_in_calculation(window,tmp_path):
    p=make_legacy(tmp_path/'00090.h5',n=21)
    t=.1+np.r_[0,np.cumsum(np.resize([.010,.011],20))]
    with h5py.File(p,'r+') as f:
        f['S00001/instrument/motors/th/value'][...]=t;f['S00001/instrument/motors/tth/value'][...]=2*t
    bind(window,p);w=window;edit=w.lineEdit_instrument_sampleCurvature;ref=m._reference_angle_step(t)
    k=-.12345678901234567;edit.setText(repr(k));w.f_SFM_reflectivityPreview_load()
    assert w._sfm_valid and w.lineEdit_curvature_reference.text()==''
    assert w.lineEdit_curvature_reference.placeholderText()==f'Auto: {ref:.3f} deg'
    assert w._sfm_results[0]['core']['angular_curvature']['reference_step_deg']==ref
    w.comboBox_curvature_convention.setCurrentIndex(1)
    assert edit.exactValue()==float(ref*np.tan(k)) and edit.exactValue()!=float(edit.text())
    assert repr(edit.exactValue()) in edit.toolTip()
    # Exercise genuine user key input, not a programmatic numeric assignment.
    from PySide6.QtTest import QTest
    edit.selectAll();QTest.keyClicks(edit,'0.000123');assert edit.exactValue()==.000123
    assert 'Full stored value:' not in edit.toolTip()


def test_explicit_reference_available_in_direct_convention_without_scan(window):
    w=window;combo=w.comboBox_curvature_convention;edit=w.lineEdit_instrument_sampleCurvature
    combo.setCurrentIndex(1);edit.setText('0.000123456789')
    w.button_curvature_advanced.setChecked(True)
    ref=w.lineEdit_curvature_reference;assert ref.isEnabled()
    ref.setText('0.0105678912345');ref.formatExactValue(3)
    expected=float(np.arctan(edit.exactValue()/ref.exactValue()))
    combo.setCurrentIndex(0)
    assert edit.text()==f'{expected:.6f}' and edit.exactValue()==expected
    combo.setCurrentIndex(1);assert edit.exactValue()==.000123456789
