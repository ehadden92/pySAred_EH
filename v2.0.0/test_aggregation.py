"""Original-count pooling, actual broadening, native shear and full GUI replay."""
import json
from pathlib import Path
import numpy as np
import h5py
import pytest
from test_pysared_v160 import m,app,window,make_legacy,make_nomad,make_current_nomad,bind,dispose_window,add_direct_beam


@pytest.fixture
def aggregate(app,monkeypatch):
    for name in ['warning','critical','information']:monkeypatch.setattr(m.QtWidgets.QMessageBox,name,lambda *a,**k:m.QtWidgets.QMessageBox.Ok)
    w=m.AggregationWindow()
    with m.QtCore.QSignalBlocker(w.comboBox_footprintCoverage):w.comboBox_footprintCoverage.setCurrentIndex(w.comboBox_footprintCoverage.findData(m._FOOTPRINT_LEGACY))
    yield w;dispose_window(w)


def repeat(path,offset=0.,scale=1,nomad=False,channels=('uu',)):
    if nomad:make_current_nomad(path)
    else:make_legacy(path,channels=channels)
    with h5py.File(path,'r+') as f:
        f.attrs['synthetic_acquisition_id']=path.stem
        if not nomad:
            root=f['S00001'];root['instrument/motors/th/value'][...]+=offset;root['instrument/motors/tth/value'][...]+=2*offset
            data=root['instrument/scalers/data'][...];data[:,:5]*=scale;data[:,-1]*=scale;root['instrument/scalers/data'][...]=data
            for name in root['instrument/detectors']:
                ds=root['instrument/detectors/'+name+'/data'];ds[...]=ds[...]*scale
    return path


def build(w,paths,epsilon=1e-8,width=None):
    w.add_aggregate_files([str(p) for p in paths]);w.checkBox_aggregate_state.setChecked(True);w.lineEdit_aggregate_state.setText('Same synthetic sample/state and apparatus configuration.')
    w.lineEdit_aggregate_epsilon.setText(str(epsilon));w.checkBox_aggregate_rebin.setChecked(width is not None)
    if width is not None:w.lineEdit_aggregate_bin.setText(str(width))
    d=w._build_aggregation_checked()
    assert d is not None,w.statusbar.currentMessage()
    w._background_manual=True;w._set_background_rectangle([8,24,12,20]);w.f_SFM_reflectivityPreview_load()
    return d


def test_union_groups_boundaries_epsilon_and_zero_omission():
    x=np.array([.2,0.,.1,.10000001,.9,.3])
    groups=m._aggregate_groups(x,2e-8);assert len(groups)==5
    assert sorted(np.concatenate(groups).tolist())==list(range(6))
    # Complete span, not transitive nearest-neighbour chaining.
    groups=m._aggregate_groups([0,.0005,.001],.0006);assert [len(g) for g in groups]==[2,1]
    groups=m._aggregate_groups([0,.1,.2,.9],1e-8,.1)
    assert len(groups)==4 and all(len(g)==1 for g in groups)
    for bad in [-1,np.nan,.00060001]:
        with pytest.raises(ValueError):m._aggregate_groups(x,bad)
    with pytest.raises(ValueError):m._aggregate_groups(x,1e-8,0)
    with pytest.raises(ValueError,match='too small'):m._aggregate_groups(x,1e-8,1e-310)


def test_spin_flip_subset_cannot_be_inferred_or_declared_as_nr(aggregate,tmp_path):
    a=make_current_nomad(tmp_path/'00170.nxs',pairs=[(0,1)]*8)
    d=m.AggregateDataset([a],aggregate,attestation='same')
    try:assert d.mode=='PNR'
    finally:d.close()
    with pytest.raises(ValueError,match='single recorded channel'):m.AggregateDataset([a],aggregate,mode='NR',attestation='same')


def test_open_aggregation_window_with_invalid_main_inputs_stays_usable(window):
    window.lineEdit_instrument_wavelength.setText('invalid')
    child=window.open_aggregation_window()
    try:
        assert child.dataset is None and child._aggregate_pending
        assert 'default settings' in child.statusbar.currentMessage()
        assert child._read_reduction_settings(True)['wavelength']>0
    finally:child.close()


def test_aggregation_conditions_remain_reachable_on_small_screens(aggregate,app):
    aggregate.resize(1120,700);aggregate.show()
    for _ in range(4):app.processEvents()
    area=aggregate.tab_aggregate_inputs
    assert isinstance(area,m.QtWidgets.QScrollArea)
    area.ensureWidgetVisible(aggregate.lineEdit_aggregate_state)
    app.processEvents()
    assert area.viewport().height()>0 and area.widget() is aggregate._aggregate_inputs_content
    assert not aggregate.lineEdit_aggregate_state.visibleRegion().isEmpty()


def test_actual_resolution_mixture_not_nominal_bin_width():
    q=np.array([.01,.012]);sig=np.array([.0001,.0002]);w=np.array([1.,3.]);groups=[np.arange(2)]
    mean,width,spread,weights=m._aggregate_resolution(q,sig,w,groups)
    assert np.isclose(mean[0],.0115) and np.isclose(spread[0],.002)
    expected=.25*(sig[0]**2+(.01-.0115)**2)+.75*(sig[1]**2+(.012-.0115)**2)
    assert np.isclose(width[0]**2,expected)
    mean,width,spread,_=m._aggregate_resolution([.01,.01],[.0001,.0001],[1,1],groups)
    assert width[0]==.0001 and spread[0]==0


def test_unwarped_pool_original_monitor_and_shared_reference_covariance():
    net=np.array([100.,250.,80.,-5.]);var=np.array([110.,280.,90.,10.]);e=np.array([1000.,2000.,800.,600.]);base=np.array([.2,.3,.4,.5]);refs=np.array([2.,2.,3.,3.]);keys=np.array(['a','a','b','b']);groups=[np.array([0,2]),np.array([1,3])]
    rv={'a':.03,'b':.04};g=base*refs
    r=m._aggregate_pool_math(net,var,e,g,groups,True,keys,refs,rv)
    def forward(n,mon,ref):return np.array([n[j].sum()/np.sum(mon[j]*base[j]*np.array([ref[k] for k in keys[j]])) for j in groups])
    jp=np.zeros((2,4));jm=np.zeros((2,4));jr=np.zeros((2,2))
    for i in range(4):
        d=np.zeros(4);d[i]=.001;jp[:,i]=(forward(net+d,e,{'a':2.,'b':3.})-forward(net-d,e,{'a':2.,'b':3.}))/.002
        jm[:,i]=(forward(net,e+d,{'a':2.,'b':3.})-forward(net,e-d,{'a':2.,'b':3.}))/.002
    for i,k in enumerate(['a','b']):
        plus={'a':2.,'b':3.};minus=plus.copy();plus[k]+=1e-5;minus[k]-=1e-5
        jr[:,i]=(forward(net,e,plus)-forward(net,e,minus))/2e-5
    expected=(jp*var)@jp.T+(jm*e)@jm.T+(jr*np.array([.03,.04]))@jr.T
    assert np.allclose(r['covariance'],expected,rtol=2e-8,atol=1e-14)
    assert r['covariance'][0,1]>0


def test_curved_bin_weight_derivatives_against_independent_finite_differences():
    n=8;cols=3;rng=np.random.default_rng(23);p=rng.uniform(50,150,(n,cols));e=np.linspace(800.,2400.,n);theta=np.arange(n)*.01;curvature=.17
    gain=np.linspace(.3,.9,n);groups=[np.array([0]),np.array([1,2]),np.array([3,4]),np.array([5,6]),np.array([7])]
    core=m._aggregate_shear_core(p,(0,3),None,e,curvature,np.zeros(n,bool),theta)
    result=m._aggregate_pool_math(core['rate']*e,np.diag(core['detector_covariance'])*e**2,e,gain,groups,True,curved=core)
    def forward(counts,mon):
        rates=np.zeros(n);valid=np.ones(n,bool)
        for x in range(cols):
            u=np.arange(n)-(x-1)*np.tan(curvature);good=(u>=0)&(u<=n-1)
            valid&=good;rates+=np.interp(u,np.arange(n),counts[:,x]/mon)
        rates[~valid]=0
        return np.array([np.sum(mon[g]*rates[g])/np.sum(mon[g]*gain[g]) for g in groups])
    jp=np.zeros((5,n*cols));jm=np.zeros((5,n))
    for j in range(p.size):
        d=np.zeros_like(p);d.flat[j]=.001;jp[:,j]=(forward(p+d,e)-forward(p-d,e))/.002
    for j in range(n):
        d=np.zeros(n);d[j]=.001;jm[:,j]=(forward(p,e+d)-forward(p,e-d))/.002
    target=(jp*p.reshape(-1))@jp.T+(jm*e)@jm.T
    valid=[1,2,3]
    assert np.allclose(result['y'][valid],forward(p,e)[valid],rtol=1e-12)
    assert np.allclose(result['covariance'][np.ix_(valid,valid)],target[np.ix_(valid,valid)],rtol=2e-8,atol=1e-12)


@pytest.mark.parametrize('norm',['none','time','monitor'])
@pytest.mark.parametrize('curvature',[0.,-.1])
def test_single_source_matches_unchanged_single_file_engine(window,aggregate,tmp_path,norm,curvature):
    path=repeat(tmp_path/'00101.h5');bind(window,path)
    with m.QtCore.QSignalBlocker(window.checkBox_reductions_divideByMonitorOrTime):window.checkBox_reductions_divideByMonitorOrTime.setChecked(norm!='none')
    window.comboBox_reductions_divideByMonitorOrTime.setCurrentText('time' if norm=='time' else 'monitor');window.lineEdit_instrument_sampleCurvature.setText(str(curvature))
    window.checkBox_reductions_subtractBkg.setChecked(True);window.f_SFM_reflectivityPreview_load();assert window._sfm_valid
    expected=window._sfm_results[0];build(aggregate,[path])
    blockers=[m.QtCore.QSignalBlocker(w) for w in aggregate.findChildren(m.QtWidgets.QLineEdit)+aggregate.findChildren(m.QtWidgets.QCheckBox)+aggregate.findChildren(m.QtWidgets.QComboBox)]
    aggregate._apply_recipe_widgets(dict(settings=expected['metadata']['settings'],roi=expected['metadata']['roi'],background_roi=expected['metadata']['background_roi'],background_detector_roi=expected['metadata']['background_detector_roi']))
    del blockers;aggregate.f_SFM_reflectivityPreview_load();assert aggregate._sfm_valid,aggregate.statusbar.currentMessage()
    actual=aggregate._sfm_results[0]
    assert np.array_equal(expected['mask'],actual['mask'])
    for key in ['y','covariance','q','sigma_q']:assert np.allclose(expected[key],actual[key],rtol=2e-12,atol=2e-13,equal_nan=True),key


def test_repeat_pool_counts_exposures_and_lazy_detector(aggregate,tmp_path):
    a=repeat(tmp_path/'00102.h5');b=repeat(tmp_path/'00103.h5',scale=2);build(aggregate,[b,a])
    aggregate.checkBox_reductions_divideByMonitorOrTime.setChecked(True);aggregate.f_SFM_reflectivityPreview_load();assert aggregate._sfm_valid,aggregate.statusbar.currentMessage()
    r=aggregate._sfm_results[0];s=r['metadata']['aggregation'];assert r['n']==9 and len(s['membership']['observations'])==18
    with h5py.File(a) as f:p=np.asarray(f['S00001/instrument/detectors/psd/data'][:,8:24,:]);mon=f['S00001/instrument/scalers/data'][:,0]
    counts=3*p[:, :,28:36].sum(axis=(1,2));assert np.allclose(r['y'],counts/(3*mon))
    assert np.allclose(np.diag(r['covariance']),counts/(3*mon)**2+counts**2/(3*mon)**3)
    with h5py.File(aggregate.dataset.path) as f:
        rr=m.H5Resolver(f['S_AGGREGATE']);stack=rr.detector_stack();assert np.isclose(stack[2,8:24,28:36].sum(),counts[2])
    assert all(len(g)==2 for g in s['membership']['bins'])


def test_miniadam_legacy_repeats_keep_recorded_slits_and_exposures(aggregate,tmp_path):
    a=make_legacy(tmp_path/'00171.h5',mini=True);b=make_legacy(tmp_path/'00172.h5',mini=True)
    with h5py.File(b,'r+') as f:
        f.attrs['unique_acquisition']='second mini repeat'
        f['S00001/instrument/detectors/psd/data'][...]*=2
        f['S00001/instrument/scalers/mon'][...]*=2
    d=build(aggregate,[a,b]);aggregate.checkBox_reductions_divideByMonitorOrTime.setChecked(True);aggregate.f_SFM_reflectivityPreview_load()
    assert aggregate._sfm_valid,aggregate.statusbar.currentMessage()
    r=aggregate._sfm_results[0]
    assert all(s['instrument']=='miniadam' for s in d.sources)
    assert np.all(r['s1']==1) and np.all(r['s2']==1)
    with h5py.File(a) as f:
        counts=np.asarray(f['S00001/instrument/detectors/psd/data'][:,8:24,28:36],float).sum(axis=(1,2));mon=f['S00001/instrument/scalers/mon'][...]
    assert np.allclose(r['y'],counts/mon) and np.allclose(r['monitor1'],3*mon)


def test_rebin_retains_every_frame_and_native_footprint_response(aggregate,tmp_path):
    a=repeat(tmp_path/'00104.h5');b=repeat(tmp_path/'00105.h5',offset=.0002);build(aggregate,[a,b],width=.3)
    aggregate.checkBox_reductions_divideByMonitorOrTime.setChecked(True);aggregate.checkBox_reductions_overilluminationCorr.setChecked(True);aggregate.lineEdit_sampleLen.setText('80');aggregate.f_SFM_reflectivityPreview_load()
    assert aggregate._sfm_valid,aggregate.statusbar.currentMessage();r=aggregate._sfm_results[0];d=aggregate.dataset;c=d.channels['uu'];stats=d.statistics('uu',aggregate._signal_detector_roi(),None)
    e=stats['m1'];theta=c['theta'];settings=r['metadata']['settings'];f=np.array([m._shape_capture(t,80,settings['shape'],a,b,settings['l1'],settings['l2']) for t,a,b in zip(theta,c['s1'],c['s2'])]);counts=stats['projection'][:,28:36].sum(axis=1)
    assert np.allclose(r['y'],[counts[g].sum()/np.sum(e[g]*f[g]) for g in c['groups']])
    membership=r['metadata']['aggregation']['membership'];assert sorted(sum(membership['bins'],[]))==list(range(18))
    assert np.any(r['sigma_q']>np.min(r['aggregate_native_sigma_q']))
    aggregate.lineEdit_instrument_sampleCurvature.setText('-.1');aggregate.f_SFM_reflectivityPreview_load()
    assert not aggregate._sfm_valid and 'same regular native' in aggregate.statusbar.currentMessage()


def test_reject_duplicate_and_mixed_slits(aggregate,tmp_path):
    a=repeat(tmp_path/'00106.h5');copy=tmp_path/'copy.h5';copy.write_bytes(a.read_bytes())
    with pytest.raises(m.AggregateValidationError,match='Duplicate'):m.AggregateDataset([a,copy],aggregate,attestation='same')
    b=repeat(tmp_path/'00107.h5')
    with h5py.File(b,'r+') as f:f['S00001/instrument/motors/s1hg/value'][...]=2
    with pytest.raises(ValueError,match='different slit'):m.AggregateDataset([a,b],aggregate,attestation='same')


def test_aggregate_summary_replay_and_original_file_change(aggregate,tmp_path):
    a=repeat(tmp_path/'00108.h5');b=repeat(tmp_path/'00109.h5',scale=2);build(aggregate,[b,a],width=.3)
    aggregate.checkBox_reductions_divideByMonitorOrTime.setChecked(True);aggregate.lineEdit_saveAt.setText(str(tmp_path/'out'));aggregate.f_button_reduceSFM();assert aggregate._sfm_valid,aggregate.statusbar.currentMessage()
    summary=next((tmp_path/'out').glob('*_summary.txt'));expected=aggregate._sfm_results[0]
    clone=m.AggregationWindow()
    try:
        replay=clone.load_aggregate_summary(str(summary),paths=[str(a),str(b)])[0]
        assert replay['metadata']['reproduction']['verified']
        assert np.allclose(replay['y'],expected['y']) and np.allclose(replay['covariance'],expected['covariance'])
        clone.lineEdit_saveAt.setText(str(tmp_path/'replayed'));clone.f_button_reduceSFM();assert 'Error:' not in clone.statusbar.currentMessage()
    finally:dispose_window(clone)
    with h5py.File(a,'r+') as f:f['S00001/instrument/detectors/psd/data'][2,10,30]+=1
    aggregate.f_SFM_reflectivityPreview_load();assert not aggregate._sfm_valid and 'changed' in aggregate.statusbar.currentMessage()


def test_legacy_matplotlib_choice_replays_in_pyqtgraph(window,tmp_path):
    a=repeat(tmp_path/'00110.h5');bind(window,a);window.f_SFM_reflectivityPreview_load();expected=window._sfm_results[0]['y'].copy()
    assert not hasattr(window,'comboBox_preview_renderer') and window.graphicsView_SFM_reflectivityPreview.listDataItems()
    window.lineEdit_saveAt.setText(str(tmp_path/'out'));window.f_button_reduceSFM();summary=next((tmp_path/'out').glob('*_summary.txt'));clone=m.GUI()
    recipe=m._read_reduction_recipe(summary);recipe['display']['reflectivity_renderer']='Matplotlib';recipe['recipe_sha256']=m._recipe_checksum(recipe);summary.write_text(json.dumps(recipe))
    try:clone.load_reduction_summary(str(a),str(summary));assert np.array_equal(clone._sfm_results[0]['y'],expected)
    finally:dispose_window(clone)


def test_monitor_reference_covariance_matches_poisson_monte_carlo():
    rng=np.random.default_rng(77);n=np.array([10000.,18000.,12000.,16000.]);e=np.array([1e6,2e6,1.3e6,1.8e6]);gain=np.array([.5,.7,.6,.8]);groups=[np.array([0,1]),np.array([2,3])];ref=2.;ref_var=.0004
    result=m._aggregate_pool_math(n,n,e,gain*ref,groups,True,np.array(['ref']*4),np.full(4,ref),{'ref':ref_var})
    draws=60000;counts=rng.poisson(n,(draws,4));mon=rng.poisson(e,(draws,4));reference=rng.normal(ref,np.sqrt(ref_var),draws)
    values=np.column_stack([counts[:,g].sum(axis=1)/(np.sum(mon[:,g]*gain[g],axis=1)*reference) for g in groups]);empirical=np.cov(values,rowvar=False)
    assert np.allclose(empirical,result['covariance'],rtol=.035)


def test_curvature_native_before_wider_bins_and_descending_grid(window,aggregate,tmp_path):
    a=repeat(tmp_path/'00111.h5');b=repeat(tmp_path/'00112.h5',scale=2)
    for path in [a,b]:
        with h5py.File(path,'r+') as f:
            r=f['S00001'];
            for ds in ['instrument/motors/th/value','instrument/motors/tth/value','instrument/scalers/data','instrument/detectors/psd/data']:r[ds][...]=r[ds][...][::-1]
    build(aggregate,[a,b],width=.3);aggregate.checkBox_reductions_divideByMonitorOrTime.setChecked(True);aggregate.lineEdit_instrument_sampleCurvature.setText('-.1');aggregate.f_SFM_reflectivityPreview_load()
    assert aggregate._sfm_valid,aggregate.statusbar.currentMessage();r=aggregate._sfm_results[0]
    # Independent reference is a raw-count pooled scan on its original descending grid.
    with h5py.File(a) as f:
        p=np.asarray(f['S00001/instrument/detectors/psd/data'][:,8:24,:],float).sum(axis=1)*3;theta=f['S00001/instrument/motors/th/value'][...];e=f['S00001/instrument/scalers/data'][:,0]*3
    native=m._reduce_count_profiles(p,(28,36),exposure=e,monitor_poisson=True,curvature=-.1,theta=theta)
    groups=m._aggregate_groups(theta,1e-8,.3)
    expected=np.array([np.sum(e[g]*native['rate'][g])/e[g].sum() for g in groups])
    keep=r['core']['full_support'];assert np.allclose(r['y'][keep],expected[keep],rtol=1e-12)
    assert np.linalg.eigvalsh(r['covariance'][np.ix_(r['mask'],r['mask'])]).min()>-1e-12


@pytest.mark.parametrize('channel',['Monitor1','Monitor2'])
def test_nomad_two_monitors_placeholder_zero_and_frame_conservation(aggregate,tmp_path,channel):
    a=make_current_nomad(tmp_path/'00113.nxs',trailing=3);b=make_current_nomad(tmp_path/'00114.nxs',trailing=2)
    for path in [a,b]:
        with h5py.File(path,'r+') as f:
            f.attrs['unique_acquisition']=path.stem;f['entry0/data_scan/detector_data/data'][2]=0;f['entry0/data_scan/scanned_variables/data'][4,2]=0
    d=build(aggregate,[a,b]);aggregate.checkBox_reductions_divideByMonitorOrTime.setChecked(True);aggregate.comboBox_reductions_monitorChannel.setCurrentIndex(0 if channel=='Monitor1' else 1);aggregate.f_SFM_reflectivityPreview_load()
    assert aggregate._sfm_valid,aggregate.statusbar.currentMessage();r=aggregate._sfm_results[0];mapping=r['metadata']['aggregation']['membership'];assert len(mapping['observations'])==16
    assert sorted(sum(mapping['bins'],[]))==list(range(16));assert r['y'][2]==0 and r['core']['calculable'][2]
    assert all(v['raw_frame']<8 for v in mapping['observations'])
    assert np.allclose(r['monitor1'],2*(10000+np.arange(8)*100)) and np.allclose(r['monitor2'],2*(20000+np.arange(8)*500))


def test_full_pnr_channels_have_separate_membership_and_independent_grids(aggregate,tmp_path):
    pairs=[(0,0),(1,1),(1,0),(0,1)]*3;a=make_current_nomad(tmp_path/'00115.nxs',pairs=pairs);b=make_current_nomad(tmp_path/'00116.nxs',pairs=pairs[:-1])
    with h5py.File(a) as f:slits=f['entry0/data_scan/scanned_variables/data'][2:4,:11]
    with h5py.File(b,'r+') as f:f.attrs['acquisition_id']='different';f['entry0/data_scan/scanned_variables/data'][2:4]=slits
    build(aggregate,[a,b]);aggregate.checkBox_reductions_divideByMonitorOrTime.setChecked(True);aggregate.f_SFM_reflectivityPreview_load()
    assert aggregate._sfm_valid,aggregate.statusbar.currentMessage();assert len(aggregate._sfm_results)==4
    identities=[]
    for r in aggregate._sfm_results:
        members=r['metadata']['aggregation']['membership'];assert all(v['channel']==r['pol'] for v in members['observations'])
        identities.extend((v['source_sha256'],v['raw_frame']) for v in members['observations'])
        aggregate.comboBox_SFM_detectorImage_polarisation.setCurrentText(r['pol']);aggregate.f_SFM_detectorImage_draw()
        assert not aggregate.statusbar.currentMessage().startswith('Error: detector'),aggregate.statusbar.currentMessage()
    assert len(identities)==len(set(identities))==23


def test_missing_selected_monitor_rejects_source_without_dropping_frames(aggregate,tmp_path):
    a=make_current_nomad(tmp_path/'00117.nxs');b=make_current_nomad(tmp_path/'00118.nxs',monitor2=False)
    build(aggregate,[a,b]);aggregate.checkBox_reductions_divideByMonitorOrTime.setChecked(True);aggregate.comboBox_reductions_monitorChannel.setCurrentIndex(1);aggregate.f_SFM_reflectivityPreview_load()
    assert not aggregate._sfm_valid and '00118' in aggregate.statusbar.currentMessage()
    row=next(i for i in range(aggregate.table_aggregate_sources.rowCount()) if aggregate.table_aggregate_sources.item(i,1).text()==b.name)
    assert aggregate.table_aggregate_sources.item(row,2).text()=='Rejected'
    aggregate.comboBox_reductions_monitorChannel.setCurrentIndex(0);aggregate.f_SFM_reflectivityPreview_load();assert aggregate._sfm_valid


@pytest.mark.parametrize('curvature',[0.,-.1])
def test_shared_direct_beam_saved_statistics_replay_without_reference_file(aggregate,tmp_path,curvature):
    a=repeat(tmp_path/'00119.h5');b=repeat(tmp_path/'00120.h5',scale=2);ref=repeat(tmp_path/'00121.h5',scale=3)
    build(aggregate,[a,b],width=.3);add_direct_beam(aggregate,ref);aggregate.checkBox_reductions_divideByMonitorOrTime.setChecked(True);aggregate.lineEdit_instrument_sampleCurvature.setText(str(curvature));aggregate.lineEdit_saveAt.setText(str(tmp_path/'out'));aggregate.f_button_reduceSFM()
    assert aggregate._sfm_valid,aggregate.statusbar.currentMessage();assert not aggregate.statusbar.currentMessage().startswith('Error'),aggregate.statusbar.currentMessage()
    r=aggregate._sfm_results[0];summary=next((tmp_path/'out').glob('*_summary.txt'));ref.unlink();clone=m.AggregationWindow()
    try:
        replay=clone.load_aggregate_summary(str(summary),paths=[str(a),str(b)])[0]
        assert replay['metadata']['reproduction']['verified'] and np.allclose(replay['covariance'],r['covariance'])
    finally:dispose_window(clone)


def test_aggregation_replay_failure_rolls_back_dataset_and_selection(aggregate,tmp_path):
    a=repeat(tmp_path/'00122.h5');b=repeat(tmp_path/'00123.h5');build(aggregate,[a,b]);aggregate.lineEdit_saveAt.setText(str(tmp_path/'out'));aggregate.f_button_reduceSFM()
    summary=next((tmp_path/'out').glob('*_summary.txt'));recipe=(m._read_aggregate_recipe(summary) or m._read_reduction_recipe(summary));recipe['channels'][0]['kernel_sha256']='0'*64;recipe['recipe_sha256']=m._recipe_checksum(recipe);summary.write_text(json.dumps(recipe))
    old=aggregate.dataset;old_y=aggregate._sfm_results[0]['y'].copy();old_count=aggregate.table_aggregate_sources.rowCount()
    with pytest.raises(ValueError,match='verification|reproduction'):aggregate.load_aggregate_summary(str(summary),paths=[str(a),str(b)])
    assert aggregate.dataset is old and aggregate.table_aggregate_sources.rowCount()==old_count and aggregate._sfm_valid
    assert np.array_equal(old_y,aggregate._sfm_results[0]['y'],equal_nan=True)


def test_order_independence_and_renamed_source_replay(aggregate,tmp_path):
    a=repeat(tmp_path/'00124.h5');b=repeat(tmp_path/'00125.h5',offset=.0001);build(aggregate,[a,b],width=.3);aggregate.checkBox_reductions_divideByMonitorOrTime.setChecked(True);aggregate.lineEdit_saveAt.setText(str(tmp_path/'out'));aggregate.f_button_reduceSFM()
    summary=next((tmp_path/'out').glob('*_summary.txt'));r=aggregate._sfm_results[0];moved=tmp_path/'renamed.h5';b.rename(moved);clone=m.AggregationWindow()
    try:
        replay=clone.load_aggregate_summary(str(summary),paths=[str(moved),str(a)])[0]
        assert replay['metadata']['reproduction']['verified'] and replay['metadata']['aggregation']['membership_sha256']==r['metadata']['aggregation']['membership_sha256']
    finally:dispose_window(clone)


def test_changing_combination_parameters_invalidates_export_until_rebuild(aggregate,tmp_path):
    a=repeat(tmp_path/'00126.h5');build(aggregate,[a]);assert aggregate._sfm_valid
    aggregate.lineEdit_aggregate_epsilon.setText('.0007');assert aggregate._aggregate_pending and not aggregate._sfm_valid
    assert not aggregate.pushButton_reduceSFM.isEnabled()
    with pytest.raises(ValueError,match='Epsilon'):aggregate._build_aggregation_checked()


def test_fractional_detector_counts_are_not_assumed_poisson(aggregate,tmp_path):
    a=repeat(tmp_path/'00127.h5')
    with h5py.File(a,'r+') as f:
        p=f['S00001/instrument/detectors/psd'];data=p['data'][...].astype(float);data[2,10,30]=.5;del p['data'];p['data']=data
    d=build(aggregate,[a]);aggregate.f_SFM_reflectivityPreview_load()
    assert not aggregate._sfm_valid and 'integer detector' in aggregate.statusbar.currentMessage()


def test_joint_covariance_recognizes_shared_legacy_sample_monitor(aggregate,tmp_path):
    a=repeat(tmp_path/'00128.h5',channels=('uu','dd','du','ud'))
    with h5py.File(a,'r+') as f:
        values=f['S00001/instrument/scalers/data'][...];values[:,1:5]=0;f['S00001/instrument/scalers/data'][...]=values
    build(aggregate,[a]);aggregate.checkBox_reductions_divideByMonitorOrTime.setChecked(True);aggregate.f_SFM_reflectivityPreview_load();assert aggregate._sfm_valid,aggregate.statusbar.currentMessage()
    results=aggregate._sfm_results;joint=m._aggregate_joint_statistics(results);u,d=results[:2];ui=np.flatnonzero(u['mask'])[0];di=np.flatnonzero(d['mask'])[0]
    expected=u['y'][ui]*d['y'][di]/u['monitor1'][ui]
    assert np.isclose(joint['covariance'][0,joint['offsets'][1]],expected,rtol=1e-12)
    assert any(v.startswith('sample-monitor:') for v in joint['factor_ids'])
    assert np.linalg.eigvalsh(joint['covariance']).min()>-1e-10


def test_joint_shared_unpolarized_reference_saved_and_reproduced(aggregate,tmp_path):
    a=repeat(tmp_path/'00129.h5',channels=('uu','dd','du','ud'));ref=repeat(tmp_path/'00130.h5')
    build(aggregate,[a]);add_direct_beam(aggregate,ref);aggregate.checkBox_reductions_divideByMonitorOrTime.setChecked(True);aggregate.lineEdit_saveAt.setText(str(tmp_path/'out'));aggregate.f_button_reduceSFM()
    assert aggregate._sfm_valid and not aggregate.statusbar.currentMessage().startswith('Error'),aggregate.statusbar.currentMessage()
    results=aggregate._sfm_results;joint=m._aggregate_joint_statistics(results);u,d=results[:2];key=next(iter(aggregate._db_details));stats=aggregate._db_details[key]
    i=np.flatnonzero(u['mask'])[0];j=np.flatnonzero(d['mask'])[0]
    assert np.isclose(joint['covariance'][0,joint['offsets'][1]],u['y'][i]*d['y'][j]*stats['variance']/stats['rate']**2,rtol=1e-12)
    file=next((tmp_path/'out').glob('*_joint_statistics.npz'))
    with np.load(file) as side:assert np.allclose(side['covariance'],joint['covariance'])
    summary=next((tmp_path/'out').glob('*_summary.txt'));ref.unlink();clone=m.AggregationWindow()
    try:
        replay=clone.load_aggregate_summary(str(summary),paths=[str(a)]);assert all(r['metadata']['reproduction']['verified'] for r in replay)
        assert m._aggregate_joint_statistics(replay)['fingerprint']==joint['fingerprint']
    finally:dispose_window(clone)


def test_frozen_nomad_mapping_does_not_change_other_windows_or_replay(aggregate,tmp_path):
    a=make_nomad(tmp_path/'00131.nxs',mode='pnr_4',n=4)
    before=json.loads(json.dumps(m._NOMAD_UNPACK_CONFIG_BY_FILE[str(a)]));build(aggregate,[a])
    assert m._NOMAD_UNPACK_CONFIG_BY_FILE[str(a)]==before
    expected=aggregate.dataset.frame('uu',0).copy();expected_y=aggregate._sfm_results[0]['y'].copy()
    changed=dict(before,order=['dd','uu','du','ud']);m._nomad_set_unpack_config_for_path(str(a),changed)
    current=json.loads(json.dumps(m._NOMAD_UNPACK_CONFIG_BY_FILE[str(a)]))
    aggregate.dataset._stats_cache.clear();aggregate.f_SFM_reflectivityPreview_load()
    assert np.array_equal(expected,aggregate.dataset.frame('uu',0))
    assert np.array_equal(expected_y,aggregate._sfm_results[0]['y']) and m._NOMAD_UNPACK_CONFIG_BY_FILE[str(a)]==current
    aggregate.lineEdit_saveAt.setText(str(tmp_path/'out'));aggregate.f_button_reduceSFM();summary=next((tmp_path/'out').glob('*_summary.txt'));clone=m.AggregationWindow()
    try:
        results=clone.load_aggregate_summary(str(summary),paths=[str(a)]);assert all(r['metadata']['reproduction']['verified'] for r in results)
        assert m._NOMAD_UNPACK_CONFIG_BY_FILE[str(a)]==current
    finally:dispose_window(clone)


def test_equivalent_widths_and_centroids_are_computed_in_export_coordinate(aggregate,tmp_path):
    a=repeat(tmp_path/'00132.h5')
    with h5py.File(a,'r+') as f:
        angles=np.linspace(10,50,9);f['S00001/instrument/motors/th/value'][...]=angles;f['S00001/instrument/motors/tth/value'][...]=2*angles
    build(aggregate,[a],width=60);aggregate.checkBox_reductions_divideByMonitorOrTime.setChecked(True);aggregate.comboBox_export_angle.setCurrentText('Degrees');aggregate.checkBox_export_skipFirst.setChecked(False);aggregate.f_SFM_reflectivityPreview_load()
    assert aggregate._sfm_valid,aggregate.statusbar.currentMessage();r=aggregate._sfm_results[0];k=r['aggregate_kernel'][0];w=np.asarray(k['weight']);th=np.asarray(k['theta']);sigma=np.asarray(k['sigma_theta']);mean=w@th
    assert np.isclose(r['coordinate'][0],mean)
    assert np.isclose(r['resolution'][0]**2,w@(sigma**2+(th-mean)**2))
    # Nonlinear coordinate transforms do not commute with averaging.
    assert not np.isclose(r['q'][0],4*np.pi/r['metadata']['settings']['wavelength']*np.sin(np.deg2rad(mean)),rtol=1e-4)


def test_reject_unsupported_bin_origin_in_summary(aggregate,tmp_path):
    a=repeat(tmp_path/'00133.h5');build(aggregate,[a]);aggregate.lineEdit_saveAt.setText(str(tmp_path/'out'));aggregate.f_button_reduceSFM();summary=next((tmp_path/'out').glob('*_summary.txt'));recipe=(m._read_aggregate_recipe(summary) or m._read_reduction_recipe(summary));recipe['aggregation']['bin_origin_theta_deg']=.005;recipe['recipe_sha256']=m._recipe_checksum(recipe);summary.write_text(json.dumps(recipe))
    with pytest.raises(ValueError,match='zero-origin'):m._read_aggregate_recipe(str(summary))


def test_pooled_convention_conversion_uses_signed_native_reference(aggregate,tmp_path):
    a=repeat(tmp_path/'00191.h5');b=repeat(tmp_path/'00192.h5',scale=2)
    for path in [a,b]:
        with h5py.File(path,'r+') as f:
            r=f['S00001']
            for ds in ['instrument/motors/th/value','instrument/motors/tth/value','instrument/scalers/data','instrument/detectors/psd/data']:
                r[ds][...]=r[ds][...][::-1]
            theta=r['instrument/motors/th/value'][...]
    w=aggregate;build(w,[a,b],width=.3);k=-.12345678901234567
    w.lineEdit_instrument_sampleCurvature.setText(repr(k));w.f_SFM_reflectivityPreview_load()
    assert w._sfm_valid,w.statusbar.currentMessage()
    original=w._sfm_results[0];ref=m._reference_angle_step(theta)
    assert ref<0 and w._curvature_conversion_reference()==ref
    w.comboBox_curvature_convention.setCurrentIndex(1)
    assert w.lineEdit_instrument_sampleCurvature.exactValue()==float(ref*np.tan(k))
    assert w._sfm_valid,w.statusbar.currentMessage()
    for key in ('y','covariance','mask'):np.testing.assert_array_equal(w._sfm_results[0][key],original[key])
    w.comboBox_curvature_convention.setCurrentIndex(0)
    assert w.lineEdit_instrument_sampleCurvature.exactValue()==k
