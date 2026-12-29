"""Recorded apertures, independent overlap checks and replay of all beam models."""
import copy
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from test_pysared_v160 import m, app, window, make_legacy, make_current_nomad, bind, dispose_window
from test_aggregation import aggregate, repeat, build
from test_individual_curvature import scan, individual


def vertical(path,down=2.,up=120.,centres=(0.,0.),unit='mm',mini=False):
    with h5py.File(path,'r+') as f:
        root=f[next(iter(f))]
        if 'instrument' in root:
            g=root['instrument/motors'];first,last=(3,4) if mini else (1,2)
            for name,value in [(f's{last}vg',down),(f's{first}vg',up),(f's{first}vo',None if centres is None else centres[0]),(f's{last}vo',None if centres is None else centres[1])]:
                if value is not None:g.require_group(name).create_dataset('value',data=np.atleast_1d(value)).attrs['units']=unit
        else:
            g=root['SUPERADAM/VirtualSlit']
            for name,value in [('s2v_actual_width',down),('s1v_actual_width',up),('s1v_actual_center',None if centres is None else centres[0]),('s2v_actual_center',None if centres is None else centres[1])]:
                if value is not None:g.create_dataset(name,data=np.atleast_1d(value)).attrs['units']=unit
    return path


def auto(w,shape='Disk / Ellipse',sample=20.,apply=True,normalization='conditional'):
    controls=w.findChildren(m.QtWidgets.QLineEdit)+w.findChildren(m.QtWidgets.QCheckBox)+w.findChildren(m.QtWidgets.QComboBox)
    blockers=[m.QtCore.QSignalBlocker(x) for x in controls]
    w.comboBox_sampleShape.setCurrentText(shape)
    w.lineEdit_sampleLen.setText('20')
    w.lineEdit_sampleDy.setText('' if sample is None else str(sample))
    w.checkBox_reductions_overilluminationCorr.setChecked(apply)
    w.comboBox_footprintCoverage.setCurrentIndex(w.comboBox_footprintCoverage.findData(m._FOOTPRINT_AUTO))
    w.comboBox_footprintNormalization.setCurrentIndex(w.comboBox_footprintNormalization.findData(normalization))
    w.checkBox_reductions_subtractBkg.setChecked(False)
    w.checkBox_reductions_divideByMonitorOrTime.setChecked(True)
    w.comboBox_reductions_divideByMonitorOrTime.setCurrentText('monitor')
    del blockers
    return w._read_reduction_settings(True)


def geometry(w,path,settings,pol='uu'):
    with h5py.File(path) as f:
        r=m.H5Resolver(f[next(iter(f))]);n=len(r.detector_stack(pol))
        th,tth,a,b,e=w._channel_series(r,pol,n,settings)
        return m._beam_geometry_from_resolver(r,pol,n,settings,a,b)


def test_new_reduction_has_read_only_beam_fields_and_no_shape_switch(app):
    w=m.GUI()
    try:
        assert w.comboBox_footprintCoverage.currentData()==m._FOOTPRINT_PATHS
        assert w.lineEdit_beamTransverseWidth.isReadOnly() and w.lineEdit_beamLongitudinalSupport.isReadOnly()
        assert not w.comboBox_footprintCoverage.model().item(1).isEnabled()
        for shape in ['Disk / Ellipse','Square rotated by 45° / Diamond','Segment / Rectangle / Square']:
            w.comboBox_sampleShape.setCurrentText(shape)
            assert w.comboBox_sampleShape.currentText()==shape
            assert w.comboBox_footprintCoverage.currentData()==m._FOOTPRINT_PATHS
    finally:dispose_window(w)


@pytest.mark.parametrize('up,down,centres,expected',[(120,25,(0,2),25),(2,8,(0,0),2),(4,4,(0,2),2),(4,2,None,2)])
@pytest.mark.parametrize('nomad',[False,True])
def test_parallel_vertical_overlap_matches_interval_geometry(window,tmp_path,up,down,centres,expected,nomad):
    p=make_current_nomad(tmp_path/'a.nxs') if nomad else make_legacy(tmp_path/'a.h5')
    vertical(p,down,up,centres)
    b=geometry(window,p,auto(window))
    assert b['available']
    assert np.allclose(b['transverse_width_mm'],expected,rtol=0,atol=1e-14)
    assert b['vertical_divergence']=='Neglected'


@pytest.mark.parametrize('unit,value,expected',[('mm',2.,2.),('cm',.2,2.),('m',.002,2.),('um',2000.,2.),('0',2.,2.)])
def test_vertical_units_are_explicit_and_converted(window,tmp_path,unit,value,expected):
    p=vertical(make_legacy(tmp_path/'units.h5'),value,up=None,unit=unit)
    b=geometry(window,p,auto(window))
    assert np.allclose(b['transverse_width_mm'],expected)
    assert 'upstream' in ' '.join(b['notes']).lower()
    assert b['sources'][0]['source_unit']==unit


@pytest.mark.parametrize('bad,unit',[(0,'mm'),(-1,'mm'),(np.nan,'mm'),(2,'furlong')])
def test_invalid_vertical_metadata_cannot_be_used_for_shape_correction(window,tmp_path,bad,unit):
    p=vertical(make_legacy(tmp_path/'bad.h5'),bad,unit=unit)
    with pytest.raises(ValueError,match='file-derived shape correction'):
        geometry(window,p,auto(window))


def test_missing_vertical_information_only_blocks_a_correction_that_needs_it(window,tmp_path):
    p=make_legacy(tmp_path/'missing.h5');bind(window,p)
    with pytest.raises(ValueError,match='No recorded downstream'):
        window._compute_scan_reduction(str(p),auto(window))
    raw=window._compute_scan_reduction(str(p),auto(window,apply=False))[0]
    assert not raw['metadata']['beam_geometry']['available']
    assert np.all(raw['footprint']==1.) and np.isnan(raw['predicted_footprint']).all()
    rect=window._compute_scan_reduction(str(p),auto(window,shape='Segment / Rectangle / Square',sample=None))[0]
    assert np.isfinite(rect['y'][rect['mask']]).all()
    with pytest.raises(ValueError,match='transverse sample size'):
        auto(window,sample=None)


def test_recorded_apertures_with_no_parallel_overlap_are_refused(window,tmp_path):
    p=vertical(make_legacy(tmp_path/'no_overlap.h5'),2,2,centres=(0,3))
    with pytest.raises(ValueError,match='positive overlap'):
        geometry(window,p,auto(window))


@pytest.mark.parametrize('mini',[False,True])
def test_variable_vertical_openings_use_native_observation_responses(window,tmp_path,mini):
    heights=np.linspace(1.,8.,9)
    p=vertical(make_legacy(tmp_path/'variable.h5',mini=mini),heights,mini=mini)
    bind(window,p);s=auto(window,shape='Square rotated by 45° / Diamond')
    r=window._compute_scan_reduction(str(p),s)[0]
    expected=np.array([m._shape_capture_finite(max(0,th),s['sample_length'],s['shape'],a,b,s['l1'],s['l2'],height,20.) for th,a,b,height in zip(r['theta'],r['s1'],r['s2'],heights)])
    assert np.array_equal(r['predicted_footprint'],expected)
    assert np.allclose(r['metadata']['beam_geometry']['transverse_width_mm'],heights)
    assert ' to ' in window.lineEdit_beamTransverseWidth.text()
    assert m._numeric_fingerprint(r)['beam_geometry']==m._beam_geometry_digest(r['metadata']['beam_geometry'])


def test_per_frame_nexus_vertical_width_takes_priority_and_tracks_states(window,tmp_path):
    pairs=[(1,1),(1,0),(0,1),(0,0),(0,1),(1,1),(0,0),(1,0)]
    p=vertical(make_current_nomad(tmp_path/'states.nxs',pairs=pairs,trailing=3),99.)
    values=np.r_[np.arange(1.,9.),0.,0.,0.]
    with h5py.File(p,'r+') as f:
        v=f['entry0/data_scan/scanned_variables'];data=v['data'][()]
        del v['data'];v['data']=np.vstack([data,values])
        for key,value in [('name','s2v'),('label','Height'),('property','Height'),('unit','mm')]:
            a=v['variables_names/'+key][()].astype('S64');del v['variables_names/'+key];v['variables_names/'+key]=np.r_[a,np.array([value],dtype='S64')]
    with h5py.File(p) as f:
        resolver=m.H5Resolver(f['entry0'])
        for pol in resolver.pol_list():
            ids=m._nomad_frame_indices(resolver,pol)
            b=geometry(window,p,auto(window),pol)
            assert b['available'] and b['transverse_width_mm']==values[ids].tolist()
            assert b['sources'][0]['kind']=='per_frame_scanned_vertical_width'


@pytest.mark.parametrize('norm',['conditional','full_beam'])
def test_file_beam_single_summary_replay_and_geometry_verification(window,tmp_path,norm):
    p=vertical(make_legacy(tmp_path/'replay.h5'),40.);bind(window,p)
    s=auto(window,normalization=norm);r=window._compute_scan_reduction(str(p),s)[0]
    path=window._export_result(str(tmp_path/'a.dat'),r);summary=tmp_path/'a_summary.txt'
    window._write_quantitative_summary(str(summary),[r],[path])
    recipe=m._read_reduction_recipe(summary)
    assert recipe['engine']==m._SUMMARY_AUTO_ENGINE
    assert recipe['channels'][0]['beam_geometry']['transverse_width_mm']==[40.]*9
    assert recipe['channels'][0]['settings']['beam_transverse_width_mm'] is None
    text=summary.read_text();assert 'vertical divergence is neglected' in text and 'Vertical beam height B_y (mm): 40.0' in text
    again=window.load_reduction_summary(str(p),str(summary))[0]
    assert again['metadata']['reproduction']['verified'] and np.array_equal(again['covariance'],r['covariance'])
    bad=copy.deepcopy(recipe);bad['channels'][0]['beam_geometry']['transverse_width_mm'][0]=12.;bad['recipe_sha256']=m._recipe_checksum(bad)
    with pytest.raises(ValueError,match='beam geometry verification'):
        m._validate_recipe(bad)
    bad=copy.deepcopy(recipe);bad['engine']=m._SUMMARY_FINITE_ENGINE;bad['recipe_sha256']=m._recipe_checksum(bad)
    with pytest.raises(ValueError,match='file-beam reduction engine'):
        m._validate_recipe(bad)


def test_full_incident_normalization_changes_only_known_factor_and_not_db_choice(window,tmp_path):
    p=vertical(make_legacy(tmp_path/'normalization.h5'),40.);bind(window,p)
    a=window._compute_scan_reduction(str(p),auto(window))[0]
    b=window._compute_scan_reduction(str(p),auto(window,normalization='full_beam'))[0]
    assert np.array_equal(b['footprint'],a['footprint']/2)
    assert np.allclose(b['y'],a['y']*2) and np.allclose(b['covariance'],a['covariance']*4)
    window.checkBox_reductions_normalizeByDB.setChecked(True)
    assert window.comboBox_footprintNormalization.currentData()=='full_beam'


@pytest.mark.parametrize('curved',[False,True])
def test_aggregation_keeps_file_derived_native_responses_and_replays(aggregate,tmp_path,curved):
    a=vertical(scan(tmp_path/'a.h5'),np.linspace(1.,3.,9))
    b=vertical(scan(tmp_path/'b.h5',start=.14,step=.02 if curved else .01),np.linspace(1.,3.,9))
    auto(aggregate,shape='Square rotated by 45° / Diamond')
    if curved:d,r=individual(aggregate,[a,b])
    else:
        d=build(aggregate,[a,b],width=.1);aggregate.f_SFM_reflectivityPreview_load()
        assert aggregate._sfm_valid,aggregate.statusbar.currentMessage()
        r=aggregate._sfm_results[0]
    expected=[d.sources[v[3]]['sha256'] for v in d.channels['uu']['observations']]
    records=r['metadata']['beam_geometry'];assert len(records['transverse_width_mm'])==len(expected)
    assert r['metadata']['reduction_engine']==(m._AGGREGATE_AUTO_INDIVIDUAL_ENGINE if curved else m._AGGREGATE_AUTO_ENGINE)
    output=aggregate._export_result(str(tmp_path/'combined.dat'),r);summary=tmp_path/'combined_summary.txt'
    m._write_aggregate_summary(aggregate,str(summary),[r],[output]);m._read_aggregate_recipe(summary)
    again=aggregate.load_aggregate_summary(str(summary),paths=[str(a),str(b)])[0]
    assert again['metadata']['reproduction']['verified']
    assert np.array_equal(again['covariance'],r['covariance']) and np.array_equal(again['y'],r['y'],equal_nan=True)
    if not curved:
        settings=r['metadata']['settings'];c=d.channels['uu'];stats=d.statistics('uu',aggregate._signal_detector_roi(),None)
        fp=m._footprint_predictions(c['theta']-settings['offset'],c['s1'],c['s2'],settings,records)
        left,right=aggregate._signal_detector_roi()[2:]
        for j,g in enumerate(c['groups']):
            assert np.isclose(r['y'][j],stats['projection'][g,left:right].sum()/np.sum(stats['m1'][g]*settings['scale']*fp[g]))


def test_raw_pooling_with_curvature_refuses_different_native_vertical_responses(aggregate,tmp_path):
    a=vertical(scan(tmp_path/'a.h5'),np.linspace(1.,3.,9))
    b=vertical(scan(tmp_path/'b.h5'),np.linspace(3.,1.,9))
    auto(aggregate);aggregate.lineEdit_instrument_sampleCurvature.setText('.2')
    build(aggregate,[a,b]);aggregate.f_SFM_reflectivityPreview_load()
    assert not aggregate._sfm_valid and 'matching vertical beam heights' in aggregate.statusbar.currentMessage()


def test_frozen_v170_finite_summary_remains_reproducible(window):
    folder=Path(__file__).parent/'examples/finite_uniform_beam'
    r=window.load_reduction_summary(str(folder/'synthetic_finite_beam.h5'),str(folder/'synthetic_finite_beam_summary.txt'))[0]
    assert r['metadata']['reproduction']['verified']
    assert window.comboBox_footprintCoverage.currentData()==m._FOOTPRINT_FINITE
    assert window.lineEdit_beamTransverseWidth.isReadOnly()


def test_file_beam_batch_exports_reproducible_summaries(window,tmp_path):
    p=vertical(make_legacy(tmp_path/'00005.h5'),2.);bind(window,p);auto(window)
    directory=tmp_path/'out';window.lineEdit_saveAt.setText(str(directory));window.f_button_reduceAll()
    summaries=list(directory.glob('*_summary.txt'));assert len(summaries)==1,window.statusbar.currentMessage()
    recipe=m._read_reduction_recipe(summaries[0]);assert recipe['engine']==m._SUMMARY_AUTO_ENGINE
    assert recipe['channels'][0]['beam_geometry']['available']


def test_file_beam_controls_remain_reachable_on_small_screens(window,aggregate,app):
    for w in [window,aggregate]:
        auto(w);w.resize(900,600);w.show();w.tabWidget_reductions.setCurrentIndex(0);app.processEvents()
        area=next(area for area,content in w._reduction_scroll_pages if content is w.tab_reductions)
        for field in [w.comboBox_footprintCoverage,w.lineEdit_beamTransverseWidth,w.lineEdit_beamLongitudinalSupport,w.lineEdit_sampleDy,w.comboBox_footprintNormalization]:
            area.ensureWidgetVisible(field);app.processEvents();assert not field.visibleRegion().isEmpty()
