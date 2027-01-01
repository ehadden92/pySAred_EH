"""Independent native correction, usable exposure and correlated statistics."""
import json
from pathlib import Path
import h5py
import numpy as np
import pytest
from test_pysared_v160 import m,app,window,make_legacy,make_current_nomad,bind,add_direct_beam,dispose_window
from test_aggregation import aggregate,repeat,build


def scan(path,start=.1,step=.01,n=9,seed=1,constant=False):
    make_legacy(path,n=n)
    with h5py.File(path,'r+') as f:
        f.attrs['unique_acquisition']=path.stem;r=f['S00001'];theta=start+step*np.arange(n)
        r['instrument/motors/th/value'][...]=theta;r['instrument/motors/tth/value'][...]=2*theta
        data=r['instrument/scalers/data'][...];data[:,:5]=10000+1000*np.arange(n)[:,None];r['instrument/scalers/data'][...]=data
        raw=np.zeros((n,32,64),np.uint32)
        if constant:raw[:,8:24,28:36]=(100+10*np.arange(n))[:,None,None]
        else:raw=np.random.default_rng(seed).poisson(3,(n,32,64)).astype(np.uint32);raw[:,8:24,28:36]+=np.random.default_rng(seed+80).poisson(100,(n,16,8)).astype(np.uint32)
        r['instrument/detectors/psd/data'][...]=raw
    return path


def individual(w,paths,shared=.3,step=.01,width=None,overrides=None):
    w.lineEdit_instrument_sampleCurvature.setText(str(shared));w.comboBox_aggregate_curvature.setCurrentIndex(1);w.lineEdit_aggregate_reference_step.setText(str(step))
    w.checkBox_reductions_divideByMonitorOrTime.setChecked(True);w.comboBox_reductions_divideByMonitorOrTime.setCurrentText('monitor')
    w.add_aggregate_files([str(p) for p in paths]);w.checkBox_aggregate_state.setChecked(True);w.lineEdit_aggregate_state.setText('Same synthetic stationary sample and apparatus.')
    for row in range(w.table_aggregate_sources.rowCount()):
        name=w.table_aggregate_sources.item(row,1).text()
        if overrides and name in overrides:w.table_aggregate_sources.item(row,4).setText(str(overrides[name]))
    w.checkBox_aggregate_rebin.setChecked(width is not None)
    if width is not None:w.lineEdit_aggregate_bin.setText(str(width))
    d=w._build_aggregation_checked();w._background_manual=True;w._set_background_rectangle([8,24,12,20]);w.f_SFM_reflectivityPreview_load()
    assert w._sfm_valid,w.statusbar.currentMessage()
    return d,w._sfm_results[0]


def test_reference_step_conversion_and_native_overrides(aggregate,tmp_path):
    a=scan(tmp_path/'01001.h5');b=scan(tmp_path/'01002.h5',start=.14,step=.02)
    d,r=individual(aggregate,[a,b]);plan=r['metadata']['aggregation']['curvature_plan']
    for s in d.sources:
        p=plan['sources'][s['sha256']]['uu'];assert np.isclose(p['angular_shear_deg_per_column'],.01*np.tan(.3))
        assert np.isclose(p['native_curvature'],.3 if s['name']==a.name else np.arctan(.5*np.tan(.3)))
    aggregate.table_aggregate_sources.item(1,4).setText('-.2');assert aggregate._aggregate_pending
    aggregate._build_aggregation_checked();aggregate.f_SFM_reflectivityPreview_load();assert aggregate._sfm_valid
    d=aggregate.dataset;plan=aggregate._sfm_results[0]['metadata']['aggregation']['curvature_plan'];s=next(s for s in d.sources if s['name']==b.name)
    assert plan['sources'][s['sha256']]['uu']['native_curvature']==-.2


def test_documented_example_invalid_exposure_and_overlap_rescue(aggregate,tmp_path):
    a=scan(tmp_path/'01003.h5',constant=True);b=scan(tmp_path/'01004.h5',start=.14,step=.02,constant=True)
    d,r=individual(aggregate,[a,b]);v=r['metadata']['aggregation']['validity'];assert r['n']==15 and r['mask'].sum()==11
    assert len(v['excluded_observations'])==6 and sum(map(len,v['active_members']))==12
    assert np.allclose(r['y'][r['mask']],1.28)
    row=int(np.argmin(abs(r['theta_raw']-.14)));members=v['active_members'][row];assert len(members)==1
    obs=d.channels['uu']['observations'][members[0]];assert d.sources[obs[3]]['name']==a.name
    assert r['monitor1'][row]==14000 and np.isclose(r['y'][row],1.28)
    row=int(np.argmin(abs(r['theta_raw']-.18)));assert len(v['active_members'][row])==1 and r['monitor1'][row]==12000
    assert len(v['empty_after_correction'])==4
    assert np.max(abs(r['covariance']-np.diag(np.diag(r['covariance']))))>0
    with h5py.File(d.path) as file:
        rr=m.H5Resolver(file['S_AGGREGATE']);raw_mon,_=rr.monitor_and_time()
        assert raw_mon[row]==30000 and r['monitor1'][row]==12000
    # Explicit provisional export cannot reintroduce incomplete source targets.
    aggregate.checkBox_export_includePartial.setChecked(True);aggregate.f_SFM_reflectivityPreview_load();assert aggregate._sfm_results[0]['mask'].sum()==11


def test_disjoint_descending_scans_and_gaps_are_safe(aggregate,tmp_path):
    a=scan(tmp_path/'01005.h5',constant=True);b=scan(tmp_path/'01006.h5',start=.5,step=-.02,constant=True)
    d,r=individual(aggregate,[a,b]);s=next(s for s in d.sources if s['name']==b.name);p=r['metadata']['aggregation']['curvature_plan']['sources'][s['sha256']]['uu']
    assert p['native_curvature']<0 and np.isclose(p['angular_shear_deg_per_column'],.01*np.tan(.3))
    assert np.allclose(r['y'][r['mask']],1.28) and r['n']==18
    assert not np.any((r['theta_raw']>.180000001)&(r['theta_raw']<.339999999))


def test_irregular_grid_angular_correction_and_explicit_zero_override(aggregate,tmp_path):
    a=scan(tmp_path/'01007.h5');b=scan(tmp_path/'01008.h5',start=.2)
    with h5py.File(b,'r+') as f:
        f['S00001/instrument/motors/th/value'][4]+=.001;f['S00001/instrument/motors/tth/value'][4]+=.002
    aggregate.lineEdit_instrument_sampleCurvature.setText('.3');aggregate.comboBox_aggregate_curvature.setCurrentIndex(1);aggregate.add_aggregate_files([str(a),str(b)]);aggregate.checkBox_aggregate_state.setChecked(True);aggregate.lineEdit_aggregate_state.setText('same')
    aggregate._build_aggregation_checked();assert aggregate._sfm_valid,aggregate.statusbar.currentMessage()
    aggregate.table_aggregate_sources.item(1,4).setText('0');aggregate._build_aggregation_checked();assert aggregate._sfm_valid,aggregate.statusbar.currentMessage()


@pytest.mark.parametrize('background',[False,True])
def test_covariance_against_independent_native_interpolation_derivatives(background):
    rng=np.random.default_rng(42);n=7;cols=4;p=rng.uniform(200,1000,(2*n,cols));e=rng.uniform(8000,15000,2*n);g=rng.uniform(.5,1.3,2*n);f=np.zeros(2*n);valid=np.zeros(2*n,bool);blocks=[]
    native=[np.arange(n),np.arange(n,2*n)];kappas=[.24,-.16];signal=(2,4) if background else (0,4);bg=(0,2) if background else None
    for indices,kappa in zip(native,kappas):
        core=m._aggregate_shear_core(p[indices],signal,bg,e[indices],kappa,np.full(n,background),np.arange(n)*.01,None,1. if background else None)
        f[indices]=core['rate'];valid[indices]=core['full_support'];blocks.append((indices,core))
    groups=[np.arange(j,min(j+3,2*n)) for j in range(0,2*n,3)]
    result=m._individual_pool_math(f,e,g,groups,valid,blocks,True,np.array(['']*(2*n)),np.ones(2*n),{})
    def forward(counts,mon):
        rates=np.zeros(2*n)
        for indices,kappa in zip(native,kappas):
            for col in range(cols):
                if col<signal[0] and not background:continue
                coefficient=-1 if background and col<2 else 1
                pos=np.arange(n)-(col-(signal[0]+signal[1]-1)/2)*np.tan(kappa)
                rates[indices]+=coefficient*np.interp(pos,np.arange(n),counts[indices,col]/mon[indices])
        return np.array([np.sum(mon[j]*rates[j])/np.sum(mon[j]*g[j]) if len(j:=x[valid[x]]) else np.nan for x in groups])
    jc=np.zeros((len(groups),p.size));jm=np.zeros((len(groups),len(e)))
    for j in range(p.size):
        delta=np.zeros_like(p);delta.flat[j]=.001;jc[:,j]=(forward(p+delta,e)-forward(p-delta,e))/.002
    for j in range(len(e)):
        delta=np.zeros_like(e);delta[j]=.001;jm[:,j]=(forward(p,e+delta)-forward(p,e-delta))/.002
    target=(jc*p.reshape(-1))@jc.T+(jm*e)@jm.T;keep=result['active']
    assert np.allclose(result['y'][keep],forward(p,e)[keep],rtol=1e-12)
    assert np.allclose(result['covariance'][np.ix_(keep,keep)],target[np.ix_(keep,keep)],rtol=1e-7,atol=1e-12)
    # A raw boundary monitor can affect a usable neighboring target even though
    # its own corrected target is excluded. Its derivative must survive.
    assert not valid[0] and np.any(abs(jm[keep,0])>1e-8)


def test_individual_replay_overrides_validity_and_moved_sources(aggregate,tmp_path):
    a=scan(tmp_path/'01009.h5');b=scan(tmp_path/'01010.h5',start=.14,step=.02)
    d,r=individual(aggregate,[a,b],overrides={b.name:-.12},width=.02);aggregate.lineEdit_saveAt.setText(str(tmp_path/'out'));aggregate.f_button_reduceSFM();summary=next((tmp_path/'out').glob('*_summary.txt'))
    recipe=(m._read_aggregate_recipe(summary) or m._read_reduction_recipe(summary));assert recipe['schema_version']==2 and recipe['engine']=='EH-raw-aggregate-2'
    moved=tmp_path/'renamed.h5';b.rename(moved);clone=m.AggregationWindow()
    try:
        rr=clone.load_aggregate_summary(str(summary),paths=[str(moved),str(a)])[0]
        assert rr['metadata']['reproduction']['verified'] and np.array_equal(rr['covariance'],r['covariance'])
        assert rr['metadata']['aggregation']['validity_sha256']==r['metadata']['aggregation']['validity_sha256']
        assert not clone.checkBox_export_includePartial.isEnabled()
        clone.lineEdit_instrument_sampleCurvature.setText('.2');clone.f_SFM_reflectivityPreview_load();assert not clone._sfm_results[0]['metadata']['reproduction']['verified']
    finally:dispose_window(clone)


def test_actual_resolution_uses_only_valid_contributors(aggregate,tmp_path):
    a=scan(tmp_path/'01011.h5');b=scan(tmp_path/'01012.h5',start=.14,step=.02)
    d,r=individual(aggregate,[a,b],width=.02);a=r['metadata']['aggregation'];c=d.channels['uu'];stats=d.statistics('uu',aggregate._signal_detector_roi(),None)
    for row,kernel in enumerate(r['aggregate_kernel']):
        active=a['validity']['active_members'][row]
        if not active:assert not r['mask'][row];continue
        expected=stats['m1'][active]/np.sum(stats['m1'][active]);assert np.allclose(kernel['weight'],expected)
        q=np.array(kernel['q']);sig=np.array(kernel['sigma_q']);mean=expected@q
        assert np.isclose(r['sigma_q'][row]**2,expected@(sig**2+(q-mean)**2))


@pytest.mark.parametrize('norm',['monitor','time','none'])
@pytest.mark.parametrize('kappa',[0.,.3])
def test_one_source_matches_single_file_with_background(aggregate,window,tmp_path,norm,kappa):
    a=scan(tmp_path/'01013.h5');bind(window,a);window.checkBox_reductions_divideByMonitorOrTime.setChecked(norm!='none');window.comboBox_reductions_divideByMonitorOrTime.setCurrentText('time' if norm=='time' else 'monitor');window.checkBox_reductions_subtractBkg.setChecked(True);window.lineEdit_instrument_sampleCurvature.setText(str(kappa));window.f_SFM_reflectivityPreview_load();expected=window._sfm_results[0]
    d,r=individual(aggregate,[a],shared=kappa);aggregate.checkBox_reductions_divideByMonitorOrTime.setChecked(norm!='none');aggregate.comboBox_reductions_divideByMonitorOrTime.setCurrentText('time' if norm=='time' else 'monitor');aggregate.checkBox_reductions_subtractBkg.setChecked(True);aggregate.f_SFM_reflectivityPreview_load();r=aggregate._sfm_results[0]
    assert np.array_equal(r['mask'],expected['mask'])
    keep=r['mask']
    assert np.allclose(r['y'][keep],expected['y'][keep],rtol=2e-12)
    assert np.allclose(r['covariance'][np.ix_(keep,keep)],expected['covariance'][np.ix_(keep,keep)],rtol=3e-12,atol=1e-12)


@pytest.mark.parametrize('monitor',[0,1])
def test_dual_monitor_nomad_native_corrections(aggregate,tmp_path,monitor):
    a=make_current_nomad(tmp_path/'01014.nxs',trailing=3);b=make_current_nomad(tmp_path/'01015.nxs',trailing=2)
    with h5py.File(b,'r+') as f:f.attrs['unique_acquisition']='second'
    d,r=individual(aggregate,[a,b],shared=-.1);aggregate.comboBox_reductions_monitorChannel.setCurrentIndex(monitor);aggregate.f_SFM_reflectivityPreview_load();assert aggregate._sfm_valid
    r=aggregate._sfm_results[0];assert len(r['metadata']['aggregation']['membership']['observations'])==16
    selected='m1' if monitor==0 else 'm2';stats=d.statistics('uu',aggregate._signal_detector_roi(),None)
    for row,g in enumerate(r['metadata']['aggregation']['validity']['active_members']):
        if g:assert np.isclose(r['core']['exposure'][row],stats[selected][g].sum())


def test_individual_shared_monitor_and_reference_joint_replay(aggregate,tmp_path):
    a=repeat(tmp_path/'01016.h5',channels=('uu','dd','du','ud'));ref=repeat(tmp_path/'01017.h5')
    with h5py.File(a,'r+') as f:
        v=f['S00001/instrument/scalers/data'][...];v[:,1:5]=0;f['S00001/instrument/scalers/data'][...]=v
    individual(aggregate,[a],shared=.3,step=.1125);add_direct_beam(aggregate,ref);aggregate.lineEdit_saveAt.setText(str(tmp_path/'out'));aggregate.f_button_reduceSFM();assert not aggregate.statusbar.currentMessage().startswith('Error'),aggregate.statusbar.currentMessage()
    joint=m._aggregate_joint_statistics(aggregate._sfm_results);assert len(aggregate._sfm_results)==4
    assert any(v.startswith('sample-monitor:') for v in joint['factor_ids']) and any(v.startswith('reference:') for v in joint['factor_ids'])
    assert np.linalg.eigvalsh(joint['covariance']).min()>-1e-12
    ref.unlink();clone=m.AggregationWindow()
    try:
        clone.load_aggregate_summary(str(next((tmp_path/'out').glob('*_summary.txt'))),paths=[str(a)])
        assert all(r['metadata']['reproduction']['verified'] for r in clone._sfm_results)
        assert np.array_equal(m._aggregate_joint_statistics(clone._sfm_results)['covariance'],joint['covariance'])
    finally:dispose_window(clone)


def test_zero_counts_are_valid_but_unsupported_targets_are_not(aggregate,tmp_path):
    a=scan(tmp_path/'01018.h5');
    with h5py.File(a,'r+') as f:f['S00001/instrument/detectors/psd/data'][4]=0
    d,r=individual(aggregate,[a],shared=0);aggregate.checkBox_export_removeZeros.setChecked(False);aggregate.f_SFM_reflectivityPreview_load();r=aggregate._sfm_results[0]
    assert r['aggregate_source_valid'][4] and r['y'][4]==0 and r['mask'][4]
    aggregate.lineEdit_instrument_sampleCurvature.setText('1.55');aggregate.f_SFM_reflectivityPreview_load();assert aggregate._sfm_valid,aggregate.statusbar.currentMessage()
    r=aggregate._sfm_results[0];assert not np.any(r['mask']) and np.all(np.isnan(r['y']))
    assert len(r['metadata']['aggregation']['validity']['empty_after_correction'])==r['n']


def test_individual_monitor_covariance_matches_poisson_simulation():
    rng=np.random.default_rng(501);n=8;cols=4;means=np.array([np.linspace(2000,5000,n)]*cols).T;e=np.linspace(80000,130000,n);kappa=.2;core=m._aggregate_shear_core(means,(0,cols),None,e,kappa,np.zeros(n,bool),np.arange(n)*.01);groups=[np.array([j,j+1]) for j in range(0,n,2)];valid=core['full_support']
    result=m._individual_pool_math(core['rate'],e,np.ones(n),groups,valid,[(np.arange(n),core)],True,np.array(['']*n),np.ones(n),{})
    draws=40000;counts=rng.poisson(means,(draws,n,cols));mon=rng.poisson(e,(draws,n));rates=np.zeros((draws,n));native=np.arange(n)
    for col in range(cols):
        pos=native-(col-(cols-1)/2)*np.tan(kappa);left=np.clip(np.floor(pos).astype(int),0,n-1);right=np.clip(left+1,0,n-1);fraction=pos-left
        rates+=(1-fraction)[None,:]*counts[:,left,col]/mon[:,left]+fraction[None,:]*counts[:,right,col]/mon[:,right]
    values=np.column_stack([np.sum(mon[:,v]*rates[:,v],axis=1)/np.sum(mon[:,v],axis=1) for g in groups if len(v:=g[valid[g]])])
    empirical=np.cov(values,rowvar=False);target=result['covariance'][np.ix_(result['active'],result['active'])]
    assert np.allclose(np.diag(empirical),np.diag(target),rtol=.035)
    assert np.max(abs(empirical-target)/np.sqrt(np.outer(np.diag(target),np.diag(target))))<.025


def test_individual_maps_and_replay_failure_restore_controls(aggregate,tmp_path):
    a=scan(tmp_path/'01019.h5');b=scan(tmp_path/'01020.h5',start=.14,step=.02)
    d,r=individual(aggregate,[a,b]);aggregate.f_SFM_detectorImage_draw()
    for renderer in (0,1):
        aggregate.comboBox_2D_renderer.setCurrentIndex(renderer)
        for mode in ['Pixel vs. Point','Alpha_i vs. Alpha_f','Qx vs. Qz']+(['Pixel vs. Theta'] if renderer else []):
            aggregate.comboBox_SFM_2Dmap_axes.setCurrentText(mode);aggregate.f_SFM_2Dmap_draw()
            assert aggregate._sfm_map_last is not None,aggregate.statusbar.currentMessage()
    aggregate.lineEdit_saveAt.setText(str(tmp_path/'out'));aggregate.f_button_reduceSFM();summary=next((tmp_path/'out').glob('*_summary.txt'));recipe=(m._read_aggregate_recipe(summary) or m._read_reduction_recipe(summary));recipe['channels'][0]['expected']['data']='0'*64;recipe['recipe_sha256']=m._recipe_checksum(recipe);summary.write_text(json.dumps(recipe))
    original=aggregate.dataset
    with pytest.raises(ValueError,match='reproduction'):aggregate.load_aggregate_summary(str(summary),paths=[str(a),str(b)])
    assert aggregate.dataset is original and aggregate._sfm_valid
    assert aggregate.comboBox_aggregate_curvature.currentIndex()==1 and not aggregate.checkBox_export_includePartial.isEnabled()


def test_platform_roundoff_in_verified_plan():
    import copy
    plan = json.loads((Path(__file__).parent / 'examples/individual_curvature/example_results.json').read_text())
    plan = plan['source_plan']
    other = copy.deepcopy(plan)
    entry = next(iter(other['sources'].values()))['uu']
    assert m._equivalent_curvature_plan(plan, other)
    entry['native_curvature'] = float(np.nextafter(entry['native_curvature'], np.inf))
    assert m._equivalent_curvature_plan(plan, other)
    entry['native_theta_step_deg'] += 1e-14
    assert not m._equivalent_curvature_plan(plan, other)
    entry['native_theta_step_deg'] = next(iter(plan['sources'].values()))['uu']['native_theta_step_deg']
    entry['native_curvature'] += 1e-12
    assert not m._equivalent_curvature_plan(plan, other)


def test_shared_aggregate_conversion_uses_exact_reference_despite_display_rounding(aggregate,tmp_path):
    a=scan(tmp_path/'01024.h5');b=scan(tmp_path/'01025.h5',start=.14,step=.02)
    k=.19345678901234567;ref=.0105678912345678
    d,r=individual(aggregate,[a,b],shared=k,step=ref,width=.03)
    w=aggregate;w.lineEdit_aggregate_reference_step.formatExactValue(3)
    assert w.lineEdit_aggregate_reference_step.text()==f'{ref:.3f}'
    assert w._curvature_options([str(a),str(b)])['curvature_reference_step']==ref
    assert w.panel_aggregate_curvature_advanced.isHidden()
    expected=float(ref*np.tan(k));w.comboBox_curvature_convention.setCurrentIndex(1)
    assert w._sfm_valid and w.lineEdit_instrument_sampleCurvature.exactValue()==expected
    np.testing.assert_array_equal(w._sfm_results[0]['y'],r['y'])
    np.testing.assert_array_equal(w._sfm_results[0]['covariance'],r['covariance'])
    w.comboBox_curvature_convention.setCurrentIndex(0)
    assert w._read_reduction_settings(True)['curvature']==k
