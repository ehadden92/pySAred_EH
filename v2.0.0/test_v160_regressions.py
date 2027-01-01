"""Regression checks for detector orientation, ROI editing and map lifecycle."""
from types import SimpleNamespace
import json
import numpy as np
import pytest
from test_pysared_v160 import m, app, window, make_legacy, bind, dispose_window


def block_set(widget, value):
    with m.QtCore.QSignalBlocker(widget):
        if isinstance(widget, m.QtWidgets.QCheckBox):widget.setChecked(value)
        elif isinstance(widget, m.QtWidgets.QComboBox):widget.setCurrentText(value)
        else:widget.setText(str(value))


def test_direct_beam_trajectory_and_specular_coordinates(window):
    settings=dict(window._read_reduction_settings(True),_detector_columns=1024)
    theta=.35;tth=2*theta;reference=511.5
    pitch=settings['detector_active_width_mm']/1024
    direct=reference+settings['detector_distance']*np.tan(np.deg2rad(tth))/pitch
    ai,af=m._map_coordinates([theta],[tth],[reference,direct],settings,reference,False,'Alpha_i vs. Alpha_f')
    assert direct>reference and np.allclose(ai,theta)
    assert np.allclose(af,[theta,-theta],atol=1e-13)
    qx,qz=m._map_coordinates([theta],[tth],[reference,direct],settings,reference,False,'Qx vs. Qz')
    assert np.allclose([qx[0,1],qz[0,1]],0,atol=1e-13)
    assert np.isclose(qz[0,0],4*np.pi/settings['wavelength']*np.sin(np.deg2rad(theta)))
    _,reverse=m._map_coordinates([theta],[tth],[reference,direct],settings,reference,True,'Alpha_i vs. Alpha_f')
    assert reverse[0,1]>theta


def test_default_background_and_edge_fallback():
    assert m._suggest_background_rectangle([10,30,200,230],(1024,1024))==[10,30,140,170]
    assert m._suggest_background_rectangle([10,30,5,35],(1024,1024))==[10,30,65,95]
    assert m._suggest_background_rectangle([0,5,20,40],(32,64)) is None


def test_independent_background_area_and_shared_monitor():
    signal=np.zeros((4,12));background=np.zeros_like(signal)
    signal[:,4:8]=np.arange(4)[:,None]+30
    background[:,4:10]=np.arange(4)[:,None]+5
    monitor=np.array([10000.,12000.,15000.,18000.]);area=4/3
    result=m._reduce_count_profiles(signal,(4,8),(4,10),monitor,True,
        background_used=np.ones(4,bool),background_projection=background,
        background_area_scale=area,allow_column_overlap=True)
    s=signal[:,4:8].sum(axis=1);b=background[:,4:10].sum(axis=1)
    assert np.allclose(result['rate'],(s-area*b)/monitor)
    expected=(s+area**2*b)/monitor**2+(s-area*b)**2/monitor**3
    assert np.allclose(np.diag(result['covariance']),expected)
    assert np.allclose(result['covariance'],np.diag(expected))
    assert np.array_equal(result['count_image'],signal)


def test_free_background_detector_rectangle_and_overlap_rejection(window,tmp_path):
    p=make_legacy(tmp_path/'00090.h5');bind(window,p)
    window._current_detector_shape=(32,64);window._background_manual=True
    block_set(window.checkBox_background_follow_signal_y,False)
    window._set_background_rectangle([0,4,28,40])
    block_set(window.checkBox_reductions_subtractBkg,True)
    window.f_SFM_roi_update();window.f_SFM_reflectivityPreview_load()
    assert window._sfm_valid,window.statusbar.currentMessage()
    r=window._sfm_results[0];assert r['metadata']['background_detector_roi']==[0,4,28,40]
    import h5py
    with h5py.File(p) as f:a=np.asarray(f['S00001/instrument/detectors/psd/data'])
    expected=a[:,8:24,28:36].sum(axis=(1,2))-(128/48)*a[:,0:4,28:40].sum(axis=(1,2))
    assert np.allclose(r['y'],expected)
    window.lineEdit_SFM_detectorImage_roi_bkgX_left.setText('27')
    window.lineEdit_SFM_detectorImage_roi_bkgX_left.editingFinished.emit()
    assert window._background_detector_roi()==[0,4,27,40]
    previous=window._background_detector_roi()
    window.lineEdit_SFM_detectorImage_roi_bkgY_bottom.setText('12')
    window.lineEdit_SFM_detectorImage_roi_bkgY_bottom.editingFinished.emit()
    assert window._background_detector_roi()==previous
    assert window.lineEdit_SFM_detectorImage_roi_bkgX_left.isEnabled()
    window.checkBox_detector_background_roi.setChecked(True)
    window.f_SFM_detectorImage_draw()
    box=window.graphicsView_SFM_detectorImage.getView().getViewBox()
    assert len([x for x in box.addedItems if isinstance(x,m.pg.PlotCurveItem)])==2


@pytest.mark.parametrize('background_active',[False,True])
def test_full_background_summary_replay_and_single_overlays(window,tmp_path,app,background_active):
    p=make_legacy(tmp_path/'00091.h5');bind(window,p)
    window._background_manual=True
    block_set(window.checkBox_background_follow_signal_y,False)
    window._set_background_rectangle([0,4,28,40])
    block_set(window.checkBox_reductions_subtractBkg,background_active)
    window.f_SFM_roi_update()
    window.checkBox_detector_background_roi.setChecked(True);window.checkBox_2D_background_roi.setChecked(True)
    window.lineEdit_saveAt.setText(str(tmp_path/'out'));window.f_button_reduceSFM()
    assert window._sfm_valid
    original=window._sfm_results[0];summary=next((tmp_path/'out').glob('*_summary.txt'))
    recipe=(m._read_aggregate_recipe(summary) or m._read_reduction_recipe(summary))
    assert recipe['display']['pixel_angle_sign']==-1
    assert recipe['display']['background_detector_roi']==[0,4,28,40]
    for mode in ['Pixel vs. Point','Alpha_i vs. Alpha_f','Qx vs. Qz','Pixel vs. Theta']:
        block_set(window.comboBox_SFM_2Dmap_axes,mode)
        for repeat in range(2):
            replay=window.load_reduction_summary(str(p),str(summary))[0];app.processEvents()
            assert replay['metadata']['reproduction']['verified']
            assert np.array_equal(original['y'],replay['y'])
            assert window._background_detector_roi()==[0,4,28,40]
            assert not window.checkBox_background_follow_signal_y.isChecked()
            assert len(window._map_roi_items)==2
            box=window.graphicsView_SFM_detectorImage.getView().getViewBox()
            assert len([x for x in box.addedItems if isinstance(x,m.pg.PlotCurveItem)])==2


@pytest.mark.parametrize('renderer',[0,1])
def test_axes_switch_resets_ranges_and_never_accumulates_rois(window,tmp_path,app,renderer):
    p=make_legacy(tmp_path/'00092.h5');bind(window,p);window.f_SFM_reflectivityPreview_load()
    before=window._sfm_results[0]['y'].copy()
    window.checkBox_2D_background_roi.setChecked(True)
    window.comboBox_2D_renderer.setCurrentIndex(renderer)
    for repeat in range(3):
        for mode in (['Pixel vs. Point','Alpha_i vs. Alpha_f','Qx vs. Qz']+(['Pixel vs. Theta'] if renderer else [])):
            window.comboBox_SFM_2Dmap_axes.setCurrentText(mode);window.f_SFM_2Dmap_draw();app.processEvents()
            assert window._sfm_map_last is not None,window.statusbar.currentMessage()
            if renderer:
                ax=window._mesh_state['axes'];ax.set_xlim(30000,31000);ax.set_ylim(40000,41000)
                window.pushButton_2D_reset.click()
                assert np.allclose(ax.get_xlim(),window._mesh_state['full_limits'][0])
                assert np.allclose(ax.get_ylim(),window._mesh_state['full_limits'][1])
                assert len(ax.get_legend().get_texts())==2
            else:
                assert len(window._map_roi_items)==2
                box=window._active_map_box();bounds=box.viewRange()
                if mode=='Qx vs. Qz':assert max(abs(v) for pair in bounds for v in pair)<1
                if mode=='Alpha_i vs. Alpha_f':assert max(abs(v) for pair in bounds for v in pair)<10
                box.setRange(xRange=(30000,31000),yRange=(40000,41000),padding=0)
                window.pushButton_2D_reset.click();app.processEvents()
                assert max(abs(v) for pair in box.viewRange() for v in pair)<10000
    assert np.array_equal(before,window._sfm_results[0]['y'])
    # Moving the signal changes the detector reference used by physical maps.
    # It must fit the new coordinate system even when theta is unchanged.
    window.comboBox_SFM_2Dmap_axes.setCurrentText('Alpha_i vs. Alpha_f')
    if renderer:
        window._mesh_state['axes'].set_xlim(30000,31000)
    else:window._active_map_box().setRange(xRange=(30000,31000),padding=0)
    block_set(window.lineEdit_SFM_detectorImage_roiX_left,30)
    block_set(window.lineEdit_SFM_detectorImage_roiX_right,38)
    window.f_SFM_2Dmap_draw();app.processEvents()
    limits=window._mesh_state['axes'].get_xlim() if renderer else window._active_map_box().viewRange()[0]
    assert max(abs(v) for v in limits)<10


def test_mesh_navigation_and_theta_export_preserve_counts(window,tmp_path,app):
    p=make_legacy(tmp_path/'00093.h5');bind(window,p);window.f_SFM_reflectivityPreview_load()
    before=window._sfm_results[0]['y'].copy()
    window.comboBox_2D_renderer.setCurrentIndex(1);window.comboBox_SFM_2Dmap_axes.setCurrentText('Pixel vs. Theta');app.processEvents()
    state=window._mesh_state;assert state is not None,window.statusbar.currentMessage()
    ax=state['axes'];full=(ax.get_xlim(),ax.get_ylim())
    x,y=[np.mean(v) for v in full]
    event=SimpleNamespace(inaxes=ax,xdata=x,ydata=y,step=1,key=None,button='up')
    window._mesh_scroll_event(event)
    assert np.isclose(np.ptp(ax.get_xlim()),.8*np.ptp(full[0]))
    assert window._mesh_scroll_h.isEnabled() and window._mesh_scroll_v.isEnabled()
    xlim=ax.get_xlim();ylim=ax.get_ylim();event.key='shift';window._mesh_scroll_event(event)
    assert not np.allclose(ax.get_xlim(),xlim) and np.allclose(ax.get_ylim(),ylim)
    window._mesh_scroll_h.setValue(10000);assert np.isclose(max(ax.get_xlim()),max(full[0]))
    window._mesh_scroll_v.setValue(0);assert np.isclose(max(ax.get_ylim()),max(full[1]))
    press=SimpleNamespace(inaxes=ax,x=100.,y=100.,button=2,key=None)
    window._mesh_press_event(press);old=ax.get_xlim();window._mesh_drag_event(SimpleNamespace(x=130.,y=110.))
    assert not np.allclose(ax.get_xlim(),old);window._mesh_release_event(press)
    window.pushButton_2D_reset.click();assert np.allclose(ax.get_xlim(),full[0])
    window.lineEdit_saveAt.setText(str(tmp_path/'export'));window.f_SFM_2Dmap_export()
    data=np.loadtxt(next((tmp_path/'export').glob('*_2D.dat')))
    r=window._sfm_results[0];rows=data[:,3].astype(int);cols=data[:,1].astype(int)
    assert data.shape==(9*64,5)
    assert np.allclose(data[:,0],r['theta'][rows])
    assert np.array_equal(data[:,4],r['raw_frame_indices'][rows])
    assert np.allclose(data[:,2],r['core']['count_image'][rows,cols])
    assert np.array_equal(before,r['y'])


def test_summary_display_error_rolls_back_full_state(window,tmp_path):
    p=make_legacy(tmp_path/'00094.h5');bind(window,p)
    window.lineEdit_saveAt.setText(str(tmp_path/'out'));window.f_button_reduceSFM()
    summary=next((tmp_path/'out').glob('*_summary.txt'));recipe=(m._read_aggregate_recipe(summary) or m._read_reduction_recipe(summary))
    previous=window._background_detector_roi();rate=window._sfm_results[0]['y'].copy()
    recipe['display']['background_detector_roi']=[8,24,28,36]
    recipe['recipe_sha256']=m._recipe_checksum(recipe);summary.write_text(json.dumps(recipe))
    with pytest.raises(ValueError,match='overlap'):window.load_reduction_summary(str(p),str(summary))
    assert window._background_detector_roi()==previous
    assert np.array_equal(rate,window._sfm_results[0]['y']) and window._sfm_valid

