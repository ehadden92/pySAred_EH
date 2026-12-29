"""Illumination controls and summary compatibility."""
import copy
from pathlib import Path
import h5py
import numpy as np
import pytest

from test_pysared_v160 import m, app, window, make_legacy, bind
from test_aggregation import aggregate, build
from test_individual_curvature import scan, individual
from test_file_beam import vertical, auto, geometry

SHAPES=['Segment / Rectangle / Square','Disk / Ellipse','Square rotated by 45° / Diamond']


def paths(w,**kwargs):
    auto(w,**kwargs)
    with m.QtCore.QSignalBlocker(w.comboBox_footprintCoverage):
        w.comboBox_footprintCoverage.setCurrentIndex(w.comboBox_footprintCoverage.findData(m._FOOTPRINT_PATHS))
    return w._read_reduction_settings(True)


@pytest.mark.parametrize('shape',SHAPES)
def test_rectangular_vertical_limit_retains_v170_kernel_exactly(shape):
    for norm in ['conditional','full_beam']:
        for th in [0,.001,.1,1,10]:
            assert m._shape_capture_vertical_profile(th,20.,shape,.2,.2,2300,290,2,2,10.,norm)==m._shape_capture_finite(th,20.,shape,.2,.2,2300,290,4,10.,norm)


@pytest.mark.parametrize('downstream_distance',[0.,290.])
def test_recorded_centres_shift_the_profile_but_do_not_create_parallel_clipping(window,tmp_path,downstream_distance):
    p=vertical(make_legacy(tmp_path/'centre.h5'),2.,2.,centres=(0.,3.))
    s=paths(window);s['l2']=downstream_distance;g=geometry(window,p,s)
    assert g['available']
    assert np.isclose(g['projected_vertical_centre_mm'][0],s['l1']*3/(s['l1']-s['l2']))
    assert np.isclose(g['transverse_width_mm'][0],2*(s['l1']+s['l2'])/(s['l1']-s['l2']))


def test_missing_upstream_needs_explicit_parallel_approximation(window,tmp_path):
    p=vertical(make_legacy(tmp_path/'mini.h5',mini=True),22.,up=None,mini=True);bind(window,p)
    with pytest.raises(ValueError,match='both recorded vertical openings'):
        window._compute_scan_reduction(str(p),paths(window))
    old=window._compute_scan_reduction(str(p),auto(window))[0]
    assert old['metadata']['beam_geometry']['available']
    rect=window._compute_scan_reduction(str(p),paths(window,shape=SHAPES[0],sample=None))[0]
    assert not rect['metadata']['beam_geometry']['available']
    assert np.isfinite(rect['y'][rect['mask']]).all()


@pytest.mark.parametrize('norm',['conditional','full_beam'])
def test_two_slit_single_summary_replay_and_new_engine(window,tmp_path,norm):
    p=vertical(make_legacy(tmp_path/'replay.h5'),2.,10.);bind(window,p)
    s=paths(window,normalization=norm);r=window._compute_scan_reduction(str(p),s)[0]
    assert np.allclose(r['metadata']['beam_geometry']['transverse_width_mm'],(s['l1']*2+s['l2']*10)/(s['l1']-s['l2']))
    out=window._export_result(str(tmp_path/'a.dat'),r);summary=tmp_path/'a_summary.txt';window._write_quantitative_summary(str(summary),[r],[out])
    recipe=m._read_reduction_recipe(summary);assert recipe['engine']==m._SUMMARY_PATH_ENGINE
    assert 'Allowed vertical paths are equally populated' in summary.read_text()
    bad=copy.deepcopy(recipe);bad['engine']=m._SUMMARY_AUTO_ENGINE;bad['recipe_sha256']=m._recipe_checksum(bad)
    with pytest.raises(ValueError,match='compatible file-beam reduction engine'):m._validate_recipe(bad)
    again=window.load_reduction_summary(str(p),str(summary))[0]
    assert again['metadata']['reproduction']['verified'] and np.array_equal(again['covariance'],r['covariance'])
    assert window.comboBox_footprintCoverage.currentData()==m._FOOTPRINT_PATHS
    assert window.lineEdit_beamTransverseWidth.isReadOnly()


@pytest.mark.parametrize('curved',[False,True])
def test_two_slit_aggregation_replays_native_profiles(aggregate,tmp_path,curved):
    a=vertical(scan(tmp_path/'a.h5'),np.linspace(1.,3.,9),10.)
    b=vertical(scan(tmp_path/'b.h5',start=.14,step=.02 if curved else .01),np.linspace(1.,3.,9),10.)
    paths(aggregate,shape=SHAPES[2])
    if curved:d,r=individual(aggregate,[a,b])
    else:
        d=build(aggregate,[a,b],width=.1);aggregate.f_SFM_reflectivityPreview_load();assert aggregate._sfm_valid,aggregate.statusbar.currentMessage();r=aggregate._sfm_results[0]
    geometry=r['metadata']['beam_geometry'];assert len(geometry['transverse_plateau_width_mm'])==len(d.channels['uu']['observations'])
    out=aggregate._export_result(str(tmp_path/'a.dat'),r);summary=tmp_path/'a_summary.txt';m._write_aggregate_summary(aggregate,str(summary),[r],[out])
    assert m._read_aggregate_recipe(summary)['engine']==(m._AGGREGATE_PATH_INDIVIDUAL_ENGINE if curved else m._AGGREGATE_PATH_ENGINE)
    again=aggregate.load_aggregate_summary(str(summary),paths=[str(a),str(b)])[0]
    assert again['metadata']['reproduction']['verified'] and np.array_equal(again['covariance'],r['covariance'])
    if not curved:
        c=d.channels['uu'];s=r['metadata']['settings'];stats=d.statistics('uu',aggregate._signal_detector_roi(),None);left,right=aggregate._signal_detector_roi()[2:]
        capture=m._footprint_predictions(c['theta']-s['offset'],c['s1'],c['s2'],s,geometry)
        for j,g in enumerate(c['groups']):assert np.isclose(r['y'][j],stats['projection'][g,left:right].sum()/np.sum(stats['m1'][g]*s['scale']*capture[g]))


def test_frozen_v171_parallel_summary_remains_exact(window):
    folder=Path(__file__).parent/'examples/automatic_apertures'
    r=window.load_reduction_summary(str(folder/'synthetic_file_beam.h5'),str(folder/'synthetic_file_beam_summary.txt'))[0]
    assert r['metadata']['reproduction']['verified']
    assert window.comboBox_footprintCoverage.currentData()==m._FOOTPRINT_AUTO


def test_curved_raw_pooling_requires_profile_shape_not_just_support(aggregate,tmp_path):
    settings=paths(aggregate);up=np.linspace(10.,12.,9);down=np.linspace(2.,3.,9)
    shift=2*settings['l2']/settings['l1']
    a=vertical(scan(tmp_path/'a.h5'),down,up)
    b=vertical(scan(tmp_path/'b.h5'),down-shift,up+2.)
    aggregate.lineEdit_instrument_sampleCurvature.setText('.2')
    build(aggregate,[a,b]);aggregate.f_SFM_reflectivityPreview_load()
    assert not aggregate._sfm_valid
    assert 'matching vertical profile shapes' in aggregate.statusbar.currentMessage()


def test_two_slit_batch_summary(window,tmp_path):
    p=vertical(make_legacy(tmp_path/'00008.h5'),2.,10.);bind(window,p);paths(window)
    directory=tmp_path/'out';window.lineEdit_saveAt.setText(str(directory));window.f_button_reduceAll()
    summaries=list(directory.glob('*_summary.txt'));assert len(summaries)==1,window.statusbar.currentMessage()
    assert m._read_reduction_recipe(summaries[0])['engine']==m._SUMMARY_PATH_ENGINE
