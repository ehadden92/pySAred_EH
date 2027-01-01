"""Numerical invariants and offscreen Qt integration for pySAred EH 1.5.0."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,importlib.util,json,hashlib
from pathlib import Path
import numpy as np
import h5py
import pytest

SOURCE=Path(__file__).with_name('pySAred_EH.py')
spec=importlib.util.spec_from_file_location('pysared_eh142_tests',SOURCE)
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)

def dispose_window(w):
 w.close();w.deleteLater();m.QtCore.QCoreApplication.sendPostedEvents(None,m.QtCore.QEvent.DeferredDelete);m.QtWidgets.QApplication.processEvents()

@pytest.fixture(scope='session')
def app():
 return m.QtWidgets.QApplication.instance() or m.QtWidgets.QApplication([])

@pytest.fixture
def window(app,monkeypatch):
 monkeypatch.setattr(m.QtWidgets.QMessageBox,'warning',lambda *a,**k:m.QtWidgets.QMessageBox.Ok)
 monkeypatch.setattr(m.QtWidgets.QMessageBox,'critical',lambda *a,**k:m.QtWidgets.QMessageBox.Ok)
 monkeypatch.setattr(m.QtWidgets.QMessageBox,'information',lambda *a,**k:m.QtWidgets.QMessageBox.Ok)
 w=m.GUI()
 with m.QtCore.QSignalBlocker(w.comboBox_footprintCoverage):w.comboBox_footprintCoverage.setCurrentIndex(w.comboBox_footprintCoverage.findData(m._FOOTPRINT_LEGACY))
 yield w;dispose_window(w)

def make_legacy(path,n=9,channels=('uu',),mini=False,zero_monitor=False):
 rng=np.random.default_rng(42);h,w=32,64
 with h5py.File(path,'w') as f:
  e=f.create_group('S00001');ins=e.create_group('instrument');ins['name']=np.bytes_('MiniADAM' if mini else 'SuperADAM')
  motors=ins.create_group('motors')
  for name,val in [('th',np.linspace(.1,1,n)),('tth',2*np.linspace(.1,1,n)),('s3hg' if mini else 's1hg',np.ones(n)),('s4hg' if mini else 's2hg',np.ones(n))]:motors.create_group(name)['value']=val
  scal=ins.create_group('scalers');counts=np.arange(n)*1000.+10000
  if zero_monitor:counts[:]=0
  names=['mon0','m1','m2','m3','m4','sec'];scal['SPEC_counter_mnemonics']=np.asarray(names,dtype='S')
  scal['data']=np.column_stack([counts]*5+[np.linspace(1,2,n)])
  if mini:scal['mon']=counts;scal['sec']=np.linspace(1,2,n)
  scal.create_group('roi')['roi']=[8,24,28,36]
  dets=ins.create_group('detectors')
  for j,pol in enumerate(channels):
   data=rng.poisson(1,(n,h,w)).astype(np.uint32);data[:,8:24,28:36]+=10+j*3
   dets.create_group('psd' if len(channels)==1 else 'psd_'+pol)['data']=data
 return path

def make_nomad(path,mode='none',n=9,incomplete=False):
 order=m._NOMAD_DEFAULT_UNPACK_ORDERS[mode];nc=len(order);nf=n*nc-(1 if incomplete else 0)
 with h5py.File(path,'w') as f:
  e=f.create_group('entry0');raw=np.ones((nf,64,32),dtype=np.uint32)
  for i in range(nf):raw[i,28:36,8:24]+=10+3*(i%nc)
  e.create_group('data_scan').create_group('detector_data')['data']=raw
  sv=e['data_scan'].create_group('scanned_variables');names=['th','tth','Monitor1','Time']
  theta=np.repeat(np.linspace(.1,1,n),nc)[:nf]
  sv['data']=np.vstack([theta,2*theta,np.full(nf,10000),np.ones(nf)])
  sv.create_group('variables_names')['label']=np.asarray(names,dtype='S')
  v=e.create_group('SUPERADAM').create_group('VirtualSlit');v['s1h_actual_width']=np.ones(nf);v['s2h_actual_width']=np.ones(nf)
 m._nomad_set_unpack_config_for_path(str(path),dict(mode=mode,order=order,user_confirmed=True,source='test'))
 return path

def bind(window,path,signal=(28,36),background=(12,20)):
 for cb in [window.comboBox_SFM_scan,window.comboBox_SFM_detectorImage_polarisation,window.comboBox_SFM_2Dmap_polarisation]:cb.blockSignals(True)
 window.tableWidget_scans.setRowCount(1)
 for i,v in enumerate([path.name,'',str(path),'']):window.tableWidget_scans.setItem(0,i,m.QtWidgets.QTableWidgetItem(v))
 window.comboBox_SFM_scan.clear();window.comboBox_SFM_scan.addItem(path.name);window.SFM_FILE=str(path)
 with h5py.File(path) as f:pols=m.H5Resolver(f[list(f.keys())[0]]).pol_list()
 for cb in [window.comboBox_SFM_detectorImage_polarisation,window.comboBox_SFM_2Dmap_polarisation]:cb.clear();cb.addItems(pols)
 for widget,val in [(window.lineEdit_SFM_detectorImage_roiY_top,8),(window.lineEdit_SFM_detectorImage_roiY_bottom,24),(window.lineEdit_SFM_detectorImage_roiX_left,signal[0]),(window.lineEdit_SFM_detectorImage_roiX_right,signal[1]),(window.lineEdit_SFM_detectorImage_roi_bkgX_left,background[0]),(window.lineEdit_SFM_detectorImage_roi_bkgX_right,background[1])]:widget.setText(str(val))
 return window

def test_zero_curvature_identity_and_input_immutability():
 a=np.arange(80,dtype=np.uint32).reshape(10,8);z,v,info=m._curvature_correct_slice_float64(a,0)
 assert np.array_equal(a,z) and z.dtype==np.float64 and v.all() and not np.shares_memory(a,z)

@pytest.mark.parametrize('k',[-.2,.2,1e-11])
@pytest.mark.parametrize('width',[7,8])
def test_geometry_sign_true_centre_and_mask(k,width):
 x=np.arange(width)+450;xc=(x[0]+x[-1])/2;d=(x-xc)*np.tan(k)
 raw=200+3*(np.arange(30)[:,None]+d)
 z,v,_=m._curvature_correct_slice_float64(raw,k,x,xc)
 truth=np.broadcast_to(200+3*np.arange(30)[:,None],raw.shape)
 assert np.allclose(z[v],truth[v],rtol=0,atol=2e-12)
 assert np.array_equal(np.isnan(z),~v)

def test_exposure_order_and_shared_monitor_covariance():
 a=np.repeat(np.array([10,20,30,40])[:,None],2,axis=1).astype(float)
 r=m._reduce_count_profiles(a,(0,2),exposure=[100,200,300,400],curvature=np.arctan(1),theta=np.arange(4))
 assert np.allclose(r['rate'][r['full_support']],.2)
 assert np.max(abs(r['covariance']-np.diag(np.diag(r['covariance']))))>0
 r2=m._reduce_count_profiles(np.ones((4,2))*100,(0,2),exposure=1000,monitor_poisson=True)
 assert np.allclose(np.diag(r2['covariance']),200/1000**2+200**2/1000**3)

def test_half_average_variance_and_covariance():
 a,v=m._resampling_operator(4,.5);c=(a.multiply(np.ones(4)*100)@a.T).toarray()
 assert c[1,1]==50 and c[1,2]==25

def test_covariance_poisson_monte_carlo():
 rng=np.random.default_rng(8123);n=6;p=np.full((n,2),100.);expo=np.full(n,10000.)
 core=m._reduce_count_profiles(p,(0,2),exposure=expo,monitor_poisson=True,curvature=np.arctan(1),theta=np.arange(n))
 trials=12000;draw=np.zeros((trials,n));md=rng.poisson(expo,(trials,n))
 for x in range(2):
  a,v=m._resampling_operator(n,(x-.5))
  draw+=(rng.poisson(p[:,x],(trials,n))/md)@a.T
 empirical=np.cov(draw,rowvar=False);target=core['covariance']
 assert np.allclose(np.diag(empirical),np.diag(target),rtol=.05)
 assert abs(empirical[2,3]/target[2,3]-1)<.08
 assert np.linalg.eigvalsh(target).min()>-1e-14

def test_background_area_zero_and_negative_signals():
 p=np.full((6,12),2.)
 r=m._reduce_count_profiles(p,(8,12),(0,8),exposure=1,background_used=np.ones(6,bool))
 assert np.allclose(r['rate'],0) and np.all(np.diag(r['covariance'])>0)
 p[:,8:12]=1
 r=m._reduce_count_profiles(p,(8,12),(0,8),exposure=1,background_used=np.ones(6,bool))
 assert np.all(r['rate']<0) and np.all(np.diag(r['covariance'])>0)
 y,c=m._normalize_reduction(r['rate'],r['covariance'],1,db_rate=100,db_variance=4,db_groups=['same']*6)
 assert np.all(y<0) and np.diag(c).min()>0 and c[0,1]>0
 y,c=m._normalize_reduction(np.zeros(6),np.eye(6)*20,1,100,4,['same']*6)
 assert np.allclose(y,0) and np.allclose(np.diag(c),20/10000)

@pytest.mark.parametrize('left,right,expected',[(0,0,list(range(10))),(1,0,list(range(1,10))),(2,3,list(range(2,7)))])
def test_skip_count_contract(left,right,expected):
 assert np.flatnonzero(m._select_reduction_rows(10,left,right)).tolist()==expected

def test_masks_apply_only_to_required_background():
 p=np.ones((10,20));used=np.zeros(10,bool);used[4:7]=True
 r=m._reduce_count_profiles(p,(10,14),(0,4),curvature=.2,background_used=used)
 assert np.array_equal(r['full_support'],(r['signal_support']==4)&(~used|(r['background_support']==4)))

@pytest.mark.parametrize('coordinate',['Qz','Degrees','Radians'])
@pytest.mark.parametrize('rounded',[False,True])
def test_resolution_derivatives_units_and_conventions(coordinate,rounded):
 theta=.5;lam=5.21;s=m._resolution_sigma_q(theta,lam,.004,1,1,2300,290,rounded)
 coeff=.68/m._SQ8LN2 if rounded else 1/np.sqrt(12)
 expected=4*np.pi/lam*np.hypot(np.cos(np.deg2rad(theta))*coeff*np.sqrt(2)/2010,np.sin(np.deg2rad(theta))*.004/m._SQ8LN2)
 assert np.isclose(s,expected)
 sf=m._coordinate_resolution(s,theta,lam,coordinate,'FWHM');ss=m._coordinate_resolution(s,theta,lam,coordinate,'sigma')
 assert np.isclose(sf/ss,m._SQ8LN2)
 if coordinate=='Degrees':assert np.isclose(ss, np.rad2deg(s/(4*np.pi/lam*np.cos(np.deg2rad(theta)))))
 h=1e-7;q=lambda th:4*np.pi/lam*np.sin(th)
 derivative=(q(np.deg2rad(theta)+h)-q(np.deg2rad(theta)-h))/(2*h)
 assert np.isclose(derivative,4*np.pi/lam*np.cos(np.deg2rad(theta)),rtol=1e-9)

def test_resolution_against_independent_uniform_aperture_ray_sampling():
 rng=np.random.default_rng(20261209);samples=200000
 s1,s2,l1,l2,theta,lam,spread=.8,.5,2300.,290.,.7,5.21,.004
 ray_angles=(rng.uniform(-s2/2,s2/2,samples)-rng.uniform(-s1/2,s1/2,samples))/(l1-l2)
 wavelengths=rng.normal(lam,lam*spread/m._SQ8LN2,samples)
 qs=4*np.pi/wavelengths*np.sin(np.deg2rad(theta)+ray_angles)
 predicted=m._resolution_sigma_q(theta,lam,spread,s1,s2,l1,l2)
 assert abs(qs.std(ddof=1)/predicted-1)<.01


def test_degenerate_spatial_beams_and_validation():
 assert m._segment_capture(.5,1,1)==.5 and m._segment_capture(2,1,1)==1
 assert np.isclose(m._segment_capture(.5,0,1),.75)
 with pytest.raises(ValueError):m._slit_halfwidths_checked(1,1,290,2300)
 with pytest.raises(ValueError):m._validate_roi((0,10,5,5),(20,20))
 with pytest.raises(ValueError):m._reduce_count_profiles(np.ones((3,4)),(0,2),exposure=[1,0,1])
 with pytest.raises(ValueError):m._reduce_count_profiles(np.ones((3,4)),(0,2),curvature=.1,theta=[0,1,3])
 with pytest.raises(ValueError):m._reduce_count_profiles(np.ones((3,4)),(0,2),curvature=np.pi/2)

@pytest.mark.parametrize('channels,mini',[(('uu',),False),(('uu',),True),(('uu','dd'),False),(('uu','dd','du','ud'),False)])
def test_legacy_and_mini_gui_exports(window,tmp_path,channels,mini):
 p=make_legacy(tmp_path/'00001.h5',channels=channels,mini=mini);bind(window,p)
 window.lineEdit_saveAt.setText(str(tmp_path/'exports'))
 window.f_SFM_reflectivityPreview_load();assert window._sfm_valid,window.statusbar.currentMessage()
 assert len(window._sfm_results)==len(channels)
 window.f_button_reduceSFM();assert not window.statusbar.currentMessage().startswith('Error'),window.statusbar.currentMessage()
 for f in (tmp_path/'exports').glob('*.dat'):
  d=np.loadtxt(f,ndmin=2);v=np.load(str(f)+'.cov.npz');meta=next(c['export_metadata'] for c in m._read_reduction_recipe(next(f.parent.glob('*_summary.txt')))['channels'] if c['export_metadata']['data_file']==f.name)
  assert len(d)==len(v['original_indices']) and np.allclose(d[:,2]**2,np.diag(v['covariance']),rtol=1e-9)
  assert meta['data_sha256']==hashlib.sha256(f.read_bytes()).hexdigest()
  assert meta['exported_original_indices']==v['original_indices'].tolist()
  assert meta['resolution_width']=='sigma'
  assert meta['column_units'][0]==meta['column_units'][3]=='angstrom^-1'
  assert meta['column_units'][1]==meta['column_units'][2]

@pytest.mark.parametrize('mode,incomplete',[('none',False),('nsf_2',False),('pnr_4',False),('nsf_2',True)])
def test_nomad_unpacking_and_unequal_lengths(window,tmp_path,mode,incomplete):
 p=make_nomad(tmp_path/'00002.nxs',mode,incomplete=incomplete);bind(window,p)
 window.f_SFM_reflectivityPreview_load();assert window._sfm_valid,window.statusbar.currentMessage()
 assert [r['pol'] for r in window._sfm_results]==m._NOMAD_DEFAULT_UNPACK_ORDERS[mode]
 if incomplete:assert window._sfm_results[0]['n']==window._sfm_results[1]['n']+1

@pytest.mark.parametrize('view',['Pixel vs. Point','Alpha_i vs. Alpha_f','Qx vs. Qz'])
def test_gui_maps_and_supported_export(window,tmp_path,view):
 p=make_legacy(tmp_path/'00003.h5');bind(window,p);window.lineEdit_saveAt.setText(str(tmp_path))
 window.lineEdit_instrument_sampleCurvature.setText('0.1');window.f_SFM_reflectivityPreview_load()
 assert window._sfm_valid,window.statusbar.currentMessage()
 window.comboBox_SFM_2Dmap_axes.blockSignals(True);window.comboBox_SFM_2Dmap_axes.setCurrentText(view)
 window.f_SFM_2Dmap_draw();assert window._sfm_map_last is not None,window.statusbar.currentMessage()
 window.f_SFM_2Dmap_export();assert list(tmp_path.glob('*_EH200_2D.dat'))


def test_invalid_settings_cannot_export_stale_values(window,tmp_path):
 p=make_legacy(tmp_path/'00004.h5');bind(window,p);window.lineEdit_saveAt.setText(str(tmp_path/'out'))
 window.f_SFM_reflectivityPreview_load();assert window._sfm_valid
 window.lineEdit_instrument_wavelength.setText('-1');window.f_button_reduceSFM()
 assert not window._sfm_valid and window.statusbar.currentMessage().startswith('Error')
 assert not list((tmp_path/'out').glob('*.dat'))

def test_file_changes_and_zero_toggle_rebuild(window,tmp_path):
 p=make_legacy(tmp_path/'00005.h5');bind(window,p);window.lineEdit_instrument_sampleCurvature.setText('0.1');window.f_SFM_reflectivityPreview_load()
 first=window._sfm_results[0]['core']['count_image'].copy()
 p2=make_legacy(tmp_path/'00006.h5');bind(window,p2);window.f_SFM_reflectivityPreview_load()
 assert np.allclose(first,window._sfm_results[0]['core']['count_image'],equal_nan=True)
 window.lineEdit_instrument_sampleCurvature.setText('0');window.f_SFM_reflectivityPreview_load()
 assert np.array_equal(window._sfm_results[0]['core']['count_image'],window._sfm_results[0]['projection'])


def test_mfm_sfm_same_zero_curvature_result(window,tmp_path):
 p=make_legacy(tmp_path/'00007.h5');bind(window,p)
 settings=window._read_reduction_settings(True);sfm=window._compute_scan_reduction(str(p),settings,True)
 settings2=window._read_reduction_settings(False);mfm=window._compute_scan_reduction(str(p),settings2,False)
 assert np.array_equal(sfm[0]['y'],mfm[0]['y']) and np.array_equal(sfm[0]['covariance'],mfm[0]['covariance'])
 window.lineEdit_saveAt.setText(str(tmp_path/'mfm'));window.f_button_reduceAll()
 assert list((tmp_path/'mfm').glob('*.dat')),window.statusbar.currentMessage()

@pytest.mark.parametrize('coordinate,unit',[('Qz','angstrom^-1'),('Degrees','degree'),('Radians','radian')])
@pytest.mark.parametrize('convention',['FWHM','sigma'])
def test_gui_export_coordinate_and_width_contract(window,tmp_path,coordinate,unit,convention):
 p=make_legacy(tmp_path/'00029.h5');bind(window,p)
 with m.QtCore.QSignalBlocker(window.comboBox_export_angle):window.comboBox_export_angle.setCurrentText(coordinate)
 with m.QtCore.QSignalBlocker(window.comboBox_export_resolutionConvention):window.comboBox_export_resolutionConvention.setCurrentIndex(window.comboBox_export_resolutionConvention.findData(convention))
 window.lineEdit_saveAt.setText(str(tmp_path/'units'));window.f_button_reduceSFM()
 files=list((tmp_path/'units').glob('*.dat'));assert len(files)==1,window.statusbar.currentMessage()
 data=np.loadtxt(files[0]);r=window._sfm_results[0];mask=r['mask']
 meta=next(c['export_metadata'] for c in m._read_reduction_recipe(next(files[0].parent.glob('*_summary.txt')))['channels'] if c['export_metadata']['data_file']==files[0].name)
 expected_x=r['q'] if coordinate=='Qz' else r['theta'] if coordinate=='Degrees' else np.deg2rad(r['theta'])
 expected_sigma=r['sigma_q'] if coordinate=='Qz' else r['sigma_q']/(4*np.pi/r['metadata']['settings']['wavelength']*np.cos(np.deg2rad(r['theta'])))
 if coordinate=='Degrees':expected_sigma=np.rad2deg(expected_sigma)
 assert np.allclose(data[:,0],expected_x[mask],rtol=1e-10)
 assert np.allclose(data[:,3],expected_sigma[mask]*(m._SQ8LN2 if convention=='FWHM' else 1),rtol=1e-10)
 assert meta['column_units'][0]==meta['column_units'][3]==unit and meta['resolution_width']==convention

def add_direct_beam(w,path):
 w.tableWidget_DB.setRowCount(1)
 w.tableWidget_DB.setItem(0,0,m.QtWidgets.QTableWidgetItem(path.name))
 w.tableWidget_DB.setItem(0,1,m.QtWidgets.QTableWidgetItem(str(path)))
 block=m.QtCore.QSignalBlocker(w.comboBox_SFM_DB);w.comboBox_SFM_DB.clear();w.comboBox_SFM_DB.addItem(path.stem);del block
 block=m.QtCore.QSignalBlocker(w.checkBox_reductions_normalizeByDB);w.checkBox_reductions_normalizeByDB.setChecked(True);del block

@pytest.mark.parametrize('norm',['none','monitor','time'])
@pytest.mark.parametrize('channels',[('uu',),('uu','dd','du','ud')])
def test_gui_direct_beam_norm_and_shared_covariance(window,tmp_path,norm,channels):
 sample=make_legacy(tmp_path/'00020.h5',channels=channels);reference=make_legacy(tmp_path/'00010.h5',channels=channels)
 bind(window,sample);add_direct_beam(window,reference)
 with m.QtCore.QSignalBlocker(window.checkBox_reductions_divideByMonitorOrTime):window.checkBox_reductions_divideByMonitorOrTime.setChecked(norm!='none')
 if norm!='none':
  with m.QtCore.QSignalBlocker(window.comboBox_reductions_divideByMonitorOrTime):window.comboBox_reductions_divideByMonitorOrTime.setCurrentText(norm)
 window.f_SFM_reflectivityPreview_load();assert window._sfm_valid,window.statusbar.currentMessage()
 for r in window._sfm_results:
  assert np.max(abs(r['covariance']-np.diag(np.diag(r['covariance']))))>0
  assert r['metadata']['direct_beam_references']
 window.lineEdit_saveAt.setText(str(tmp_path/'direct'));window.f_button_reduceSFM()
 assert len(list((tmp_path/'direct').glob('*.dat')))==len(channels),window.statusbar.currentMessage()

def test_gui_zero_net_direct_beam_stays_enabled(window,tmp_path):
 sample=make_legacy(tmp_path/'00021.h5');reference=make_legacy(tmp_path/'00011.h5')
 with h5py.File(sample,'r+') as f:f['S00001/instrument/detectors/psd/data'][...]=2
 bind(window,sample);add_direct_beam(window,reference)
 with m.QtCore.QSignalBlocker(window.checkBox_reductions_subtractBkg):window.checkBox_reductions_subtractBkg.setChecked(True)
 window.f_SFM_reflectivityPreview_load();assert window._sfm_valid,window.statusbar.currentMessage()
 r=window._sfm_results[0];assert np.allclose(r['y'],0) and np.diag(r['covariance']).min()>0
 assert window.checkBox_reductions_normalizeByDB.isChecked()

def test_gui_bad_direct_beam_is_not_silently_disabled(window,tmp_path):
 sample=make_legacy(tmp_path/'00022.h5');reference=make_legacy(tmp_path/'00012.h5')
 with h5py.File(reference,'r+') as f:f['S00001/instrument/detectors/psd/data'][...]=0
 bind(window,sample);add_direct_beam(window,reference);window.lineEdit_saveAt.setText(str(tmp_path/'bad'))
 window.f_button_reduceSFM();assert not window._sfm_valid
 assert window.checkBox_reductions_normalizeByDB.isChecked()
 assert not list((tmp_path/'bad').glob('*.dat'))

def test_missing_nomad_independent_monitor_rejected(window,tmp_path):
 p=make_nomad(tmp_path/'00023.nxs')
 with h5py.File(p,'r+') as f:
  ds=f['entry0/data_scan/scanned_variables/variables_names/label'];vals=ds[()];vals[2]=b'TotalSum';del f['entry0/data_scan/scanned_variables/variables_names/label'];f['entry0/data_scan/scanned_variables/variables_names/label']=vals
 bind(window,p)
 with m.QtCore.QSignalBlocker(window.checkBox_reductions_divideByMonitorOrTime):window.checkBox_reductions_divideByMonitorOrTime.setChecked(True)
 with m.QtCore.QSignalBlocker(window.comboBox_reductions_divideByMonitorOrTime):window.comboBox_reductions_divideByMonitorOrTime.setCurrentText('monitor')
 window.f_SFM_reflectivityPreview_load();assert not window._sfm_valid and 'Monitor1 is missing' in window.statusbar.currentMessage()

def test_actual_import_button_signal_sequence_and_clear(window,tmp_path,monkeypatch,app):
 p=make_legacy(tmp_path/'00024.h5')
 monkeypatch.setattr(m.QtWidgets.QFileDialog,'getOpenFileNames',lambda *a,**k:([str(p)],''))
 errors=[];monkeypatch.setattr(sys,'excepthook',lambda *a:errors.append(str(a[1])))
 window.pushButton_importScans.click();app.processEvents()
 assert not errors,errors
 assert window._sfm_valid,window.statusbar.currentMessage()
 assert window.tableWidget_scans.rowCount()==1
 window.resize(700,450);window.show();app.processEvents()
 assert window.width()>=700
 window.pushButton_clear.click();app.processEvents()
 assert not errors,errors
 assert window.tableWidget_scans.rowCount()==0 and not window._sfm_valid

def test_direct_beam_controls_make_scale_choice_explicit(window):
 window.checkBox_reductions_scaleFactor.setChecked(True)
 window.checkBox_reductions_normalizeByDB.setChecked(True)
 assert not window.checkBox_reductions_scaleFactor.isChecked()
 assert not window.checkBox_reductions_scaleFactor.isEnabled()
 window.checkBox_reductions_normalizeByDB.setChecked(False)
 assert window.checkBox_reductions_scaleFactor.isEnabled()

def test_export_rolls_back_on_io_failure(window,tmp_path,monkeypatch):
 p=make_legacy(tmp_path/'00025.h5');bind(window,p);window.f_SFM_reflectivityPreview_load();r=window._sfm_results[0]
 target=str(tmp_path/'rollback.dat');window._export_result(target,r)
 files=[Path(target),Path(target+'.cov.npz')];before=[f.read_bytes() for f in files]
 original=m.os.replace;failed=[False]
 def replace(src,dst):
  if str(dst)==target+'.cov.npz' and not failed[0]:failed[0]=True;raise OSError('simulated write failure')
  return original(src,dst)
 monkeypatch.setattr(m.os,'replace',replace)
 with pytest.raises(OSError):window._export_result(target,r)
 assert [f.read_bytes() for f in files]==before

def test_nomad_dialog_can_confirm_nsf_order(window,tmp_path,app):
 p=make_nomad(tmp_path/'00026.nxs',mode='nsf_2')
 with h5py.File(p) as f:info=m.H5Resolver(f['entry0']).nomad_unpack_summary()
 def accept():
  for dialog in app.topLevelWidgets():
   if isinstance(dialog,m.QtWidgets.QDialog) and 'unpacking' in dialog.windowTitle():
    for combo in dialog.findChildren(m.QtWidgets.QComboBox):
     index=combo.findText(m._NOMAD_MODE_LABELS['nsf_2'])
     if index>=0:combo.setCurrentIndex(index)
    dialog.findChild(m.QtWidgets.QDialogButtonBox).button(m.QtWidgets.QDialogButtonBox.Ok).click()
 m.QtCore.QTimer.singleShot(0,accept)
 config=window._nomad_unpacking_dialog(str(p),info)
 assert config['mode']=='nsf_2' and config['order']==['uu','dd']

def test_no_overlap_and_empty_roi_blocks_preview(window,tmp_path):
 p=make_legacy(tmp_path/'00027.h5');bind(window,p,background=(29,37))
 with m.QtCore.QSignalBlocker(window.checkBox_reductions_subtractBkg):window.checkBox_reductions_subtractBkg.setChecked(True)
 window.f_SFM_reflectivityPreview_load();assert not window._sfm_valid
 with m.QtCore.QSignalBlocker(window.checkBox_reductions_subtractBkg):window.checkBox_reductions_subtractBkg.setChecked(False)
 window.lineEdit_SFM_detectorImage_roiX_right.setText('28');window.f_SFM_reflectivityPreview_load()
 assert not window._sfm_valid and 'nonempty' in window.statusbar.currentMessage()

def test_no_internal_vertical_control_overlap(window,app):
 window.show();app.processEvents()
 assert [window.tabWidget_reductions.tabText(i) for i in range(3)]==['Reductions','Instrument','Export']
 for index,(area,content) in enumerate(window._reduction_scroll_pages):
  assert window.tabWidget_reductions.widget(index) is area
  window.tabWidget_reductions.setCurrentIndex(index);app.processEvents();content.layout().activate()
  if isinstance(content.layout(),m.QtWidgets.QVBoxLayout):
   rects=[content.layout().itemAt(i).geometry() for i in range(content.layout().count()) if content.layout().itemAt(i).widget() is not None and content.layout().itemAt(i).widget().isVisible()]
   assert all(a.bottom()<b.top() for a,b in zip(rects,rects[1:]))

def test_log_error_crossing_zero_has_no_artificial_lower_limit(window,tmp_path):
 p=make_legacy(tmp_path/'00028.h5');bind(window,p)
 window.f_SFM_reflectivityPreview_load();r=window._sfm_results[0].copy()
 r['y']=np.full(len(r['y']),.1);r['covariance']=np.eye(len(r['y']))
 with m.QtCore.QSignalBlocker(window.comboBox_SFM_reflectivityPreview_view_reflectivity):window.comboBox_SFM_reflectivityPreview_view_reflectivity.setCurrentText('Log')
 window.checkBox_SFM_reflectivityPreview_includeErrorbars.setChecked(True)
 window.graphicsView_SFM_reflectivityPreview.clear();window._plot_sfm_result(r)
 bars=[item for item in window.graphicsView_SFM_reflectivityPreview.getPlotItem().items if isinstance(item,m.pg.ErrorBarItem)]
 assert len(bars)==1 and np.all(bars[0].opts['bottom']==0)
 assert np.all(np.isfinite(bars[0].opts['top']))

def make_current_nomad(path,pairs=None,n=8,trailing=0,monitor2=True,swapped=False,duplicate_states=False,units='mm'):
 if pairs is None:pairs=[(0,0)]*n
 n=len(pairs);nf=n+trailing
 raw=np.zeros((nf,64,32),dtype=np.uint32)
 for i in range(n):raw[i,28:36,8:24]=10+i
 pairs=np.asarray(pairs)
 labels=['th','tth','Width','Width','TotalCount','Monitor1','Monitor2','Time','State1','State2']
 names=['th','tth','s1h','s2h','Detector1','Monitor1','Monitor2','Count','Flipper1','Flipper2']
 if duplicate_states:labels[-2:]=['State','State']
 values=np.zeros((10,nf));values[0,:n]=np.arange(n)*.1;values[1,:n]=2*values[0,:n]
 values[2,:n]=np.linspace(.4,.6,n);values[3,:n]=np.linspace(.05,.4,n)
 if units=='m':values[2:4]/=1000
 values[4,:n]=raw[:n].sum(axis=(1,2));values[5,:n]=10000+np.arange(n)*100
 values[6,:n]=(20000+np.arange(n)*500) if monitor2 else 0
 values[7,:n]=np.linspace(1,2,n);values[8:10,:n]=pairs.T
 if swapped:
  order=[0,1,3,2,4,5,6,7,9,8]
  labels=[labels[i] for i in order];names=[names[i] for i in order];values=values[order]
 with h5py.File(path,'w') as f:
  e=f.create_group('entry0');v=e.create_group('data_scan').create_group('scanned_variables')
  v['data']=values;g=v.create_group('variables_names')
  g['label']=np.asarray(labels,dtype='S');g['name']=np.asarray(names,dtype='S');g['property']=np.asarray(labels,dtype='S')
  g['unit']=np.asarray(['deg','deg',units,units,'','','','','',''],dtype='S')
  e['data_scan'].create_group('detector_data')['data']=raw
  ins=e.create_group('SUPERADAM');slits=ins.create_group('VirtualSlit')
  slits['s1h_actual_width']=[9.];slits['s2h_actual_width']=[8.]
  detector=ins.create_group('Detector1')
  for k,vv in [('roi_y0',8),('roi_y1',24),('roi_x0',28),('roi_x1',36)]:detector[k]=[vv]
 return path

@pytest.mark.parametrize('swapped',[False,True])
@pytest.mark.parametrize('duplicate_states',[False,True])
def test_recorded_states_and_duplicate_width_identity(tmp_path,swapped,duplicate_states):
 pairs=[(1,1),(1,0),(0,1),(0,0),(0,1),(1,1),(0,0),(1,0)]
 p=make_current_nomad(tmp_path/'00031.nxs',pairs=pairs,swapped=swapped,duplicate_states=duplicate_states)
 with h5py.File(p) as f:
  r=m.H5Resolver(f['entry0']);info=r.nomad_unpack_summary()
  assert info['source']=='flipper_states' and info['order']==['uu','dd','du','ud']
  for pol,pair in [('uu',(0,0)),('dd',(1,1)),('du',(1,0)),('ud',(0,1))]:
   indices=np.array([i for i,pair2 in enumerate(pairs) if pair2==pair])
   assert np.array_equal(m._nomad_frame_indices(r,pol),indices)
   v=r.detector_stack(pol);assert np.array_equal(v[0],f['entry0/data_scan/detector_data/data'][indices[0]].T)
   assert np.array_equal(v[::-1],np.asarray(v)[::-1])
   assert np.allclose(m._nomad_slit_source(r,1,pol)[0],np.linspace(.4,.6,8)[indices])
   assert np.allclose(m._nomad_slit_source(r,2,pol)[0],np.linspace(.05,.4,8)[indices])
   assert np.allclose(m._nomad_monitor_source(r,pol,'Monitor2')[0],20000+indices*500)

def test_placeholder_filter_preserves_real_zero_counts_and_raw_mapping(window,tmp_path):
 p=make_current_nomad(tmp_path/'00032.nxs',trailing=3)
 with h5py.File(p,'r+') as f:
  f['entry0/data_scan/detector_data/data'][2]=0
  f['entry0/data_scan/scanned_variables/data'][4,2]=0
 bind(window,p);window.f_SFM_reflectivityPreview_load();assert window._sfm_valid
 r=window._sfm_results[0];assert r['n']==8 and r['y'][2]==0 and r['core']['calculable'][2]
 assert r['metadata']['nomad']['excluded_unrecorded_frames']==[8,9,10]
 target=tmp_path/'mapped.dat';window._export_result(str(target),r)
 side=np.load(str(target)+'.cov.npz');meta=r['export_metadata']
 assert np.array_equal(side['raw_frame_indices'],np.arange(1,8))
 assert side['raw_frame_indices'].tolist()==meta['exported_raw_frame_indices']
 assert len(side['monitor1'])==len(side['monitor2'])==8

def test_zero_exposure_with_actual_detector_counts_is_not_hidden(tmp_path):
 p=make_current_nomad(tmp_path/'00033.nxs',trailing=1)
 with h5py.File(p,'r+') as f:f['entry0/data_scan/detector_data/data'][8,30,10]=1
 with h5py.File(p) as f:
  r=m.H5Resolver(f['entry0']);assert 8 in m._nomad_acquisition_info(r)['acquired_indices']

@pytest.mark.parametrize('channel',['Monitor1','Monitor2'])
def test_monitor_selection_and_variable_slits_reach_actual_exports(window,tmp_path,channel):
 p=make_current_nomad(tmp_path/'00034.nxs',trailing=2);bind(window,p)
 window.comboBox_reductions_monitorChannel.setCurrentIndex(window.comboBox_reductions_monitorChannel.findData(channel))
 window.checkBox_reductions_divideByMonitorOrTime.setChecked(True)
 window.f_SFM_reflectivityPreview_load();assert window._sfm_valid,window.statusbar.currentMessage()
 r=window._sfm_results[0];expected_exposure=10000+np.arange(8)*100 if channel=='Monitor1' else 20000+np.arange(8)*500
 assert np.allclose(r['core']['exposure'],expected_exposure)
 assert np.allclose(r['y'],128*(10+np.arange(8))/expected_exposure)
 assert np.allclose(r['s1'],np.linspace(.4,.6,8)) and np.allclose(r['s2'],np.linspace(.05,.4,8))
 assert r['metadata']['slit_sources']['S2']['kind']=='per_frame_scanned_width'
 assert np.ptp(r['sigma_q'])>0
 window.lineEdit_saveAt.setText(str(tmp_path/'export'));window.f_button_reduceSFM()
 files=list((tmp_path/'export').glob('*.dat'));assert len(files)==1
 data=np.loadtxt(files[0]);assert np.allclose(data[:,3],r['sigma_q'][r['mask']],rtol=1e-10)

@pytest.mark.parametrize('norm',['time','none'])
def test_unavailable_second_monitor_does_not_break_other_normalizations(window,tmp_path,norm):
 p=make_current_nomad(tmp_path/'00035.nxs',monitor2=False);bind(window,p)
 window.comboBox_reductions_monitorChannel.setCurrentIndex(1)
 window.checkBox_reductions_divideByMonitorOrTime.setChecked(norm!='none')
 if norm=='time':window.comboBox_reductions_divideByMonitorOrTime.setCurrentText('time')
 window.f_SFM_reflectivityPreview_load();assert window._sfm_valid,window.statusbar.currentMessage()

@pytest.mark.parametrize('missing',[False,True])
def test_selected_second_monitor_is_never_substituted(window,tmp_path,missing):
 p=make_current_nomad(tmp_path/'00036.nxs',monitor2=False)
 if missing:
  with h5py.File(p,'r+') as f:
   g=f['entry0/data_scan/scanned_variables/variables_names']
   for key in ['name','label']:
    a=g[key][...];a[6]=b'unavailable';del g[key];g[key]=a
 bind(window,p);window.checkBox_reductions_divideByMonitorOrTime.setChecked(True)
 window.comboBox_reductions_monitorChannel.setCurrentIndex(1)
 window.lineEdit_saveAt.setText(str(tmp_path/'bad'));window.f_button_reduceSFM()
 assert not window._sfm_valid and 'Monitor2' in window.statusbar.currentMessage()
 assert not list((tmp_path/'bad').glob('*.dat'))
 window.comboBox_reductions_monitorChannel.setCurrentIndex(0)
 assert window._sfm_valid,window.statusbar.currentMessage()

def test_valid_states_import_without_order_dialog_and_show_both_monitors(window,tmp_path,monkeypatch):
 p=make_current_nomad(tmp_path/'00037.nxs',trailing=2,duplicate_states=True)
 monkeypatch.setattr(window,'_nomad_unpacking_dialog',lambda *a:pytest.fail('Valid recorded states must not prompt for order'))
 assert window._configure_nomad_file(str(p),force=True)
 bind(window,p);window.f_SFM_monitors_refresh()
 table=window.tableWidget_SFM_monitors
 headers=[table.horizontalHeaderItem(i).text() for i in range(table.columnCount())]
 assert 'Monitor1' in headers and 'Monitor2' in headers
 assert 'Width [s1h]' in headers and 'Width [s2h]' in headers and 'State [Flipper1]' in headers and 'State [Flipper2]' in headers
 assert table.rowCount()==8

def test_sigma_default_and_fwhm_only_changes_width_column(window,tmp_path):
 p=make_legacy(tmp_path/'00038.h5');bind(window,p)
 assert window.comboBox_export_resolutionConvention.currentData()=='sigma'
 window.f_SFM_reflectivityPreview_load();first=window._sfm_results[0]
 window.comboBox_export_resolutionConvention.setCurrentIndex(1);second=window._sfm_results[0]
 assert second['metadata']['resolution_width']=='FWHM'
 assert np.array_equal(first['y'],second['y']) and np.array_equal(first['covariance'],second['covariance'])
 assert np.allclose(second['resolution'],first['resolution']*np.sqrt(8*np.log(2)))

def test_width_units_and_invalid_recorded_width_not_replaced_by_scalar(window,tmp_path):
 p=make_current_nomad(tmp_path/'00039.nxs',units='m');bind(window,p)
 window.f_SFM_reflectivityPreview_load();assert window._sfm_valid
 assert np.allclose(window._sfm_results[0]['s1'],np.linspace(.4,.6,8))
 with h5py.File(p,'r+') as f:f['entry0/data_scan/scanned_variables/data'][3,2]=0
 window.f_SFM_reflectivityPreview_load();assert not window._sfm_valid and 'Slit openings' in window.statusbar.currentMessage()

def test_variable_slit_direct_beam_matching_uses_selected_monitor(window,tmp_path):
 sample=make_current_nomad(tmp_path/'00041.nxs');reference=make_current_nomad(tmp_path/'00040.nxs')
 bind(window,sample);add_direct_beam(window,reference)
 window.checkBox_reductions_attenuatorDB.setChecked(False)
 window.checkBox_reductions_divideByMonitorOrTime.setChecked(True)
 window.comboBox_reductions_monitorChannel.setCurrentIndex(1)
 window.f_SFM_reflectivityPreview_load();assert window._sfm_valid,window.statusbar.currentMessage()
 assert np.allclose(window._sfm_results[0]['y'],1)
 assert len(window._sfm_results[0]['metadata']['direct_beam_references'])==8

def test_recorded_partial_spin_group_uses_actual_state_not_stride(window,tmp_path):
 pairs=[(1,1),(0,0),(0,1),(1,0),(0,0),(1,1),(0,1)]
 p=make_current_nomad(tmp_path/'00042.nxs',pairs=pairs,trailing=5);bind(window,p)
 window.f_SFM_reflectivityPreview_load();assert window._sfm_valid,window.statusbar.currentMessage()
 lengths={r['pol']:r['n'] for r in window._sfm_results}
 assert lengths==dict(uu=2,dd=2,du=1,ud=2)
 for r in window._sfm_results:
  assert np.allclose(r['projection'].sum(axis=1),128*(10+r['raw_frame_indices']))

def test_constant_down_state_retains_channel_label(window,tmp_path):
 p=make_current_nomad(tmp_path/'00043.nxs',pairs=[(1,1)]*5);bind(window,p)
 window.f_SFM_reflectivityPreview_load();assert window._sfm_valid
 assert [r['pol'] for r in window._sfm_results]==['dd']

def test_six_digit_reference_ids_do_not_collide(window,tmp_path,monkeypatch):
 sample=make_current_nomad(tmp_path/'006351.nxs')
 refs=[make_current_nomad(tmp_path/(n+'.nxs')) for n in ['006350','006352']]
 bind(window,sample)
 monkeypatch.setattr(m.QtWidgets.QFileDialog,'getOpenFileNames',lambda *a,**k:([str(p) for p in refs],''))
 window.pushButton_importDB.click()
 assert window._db_error=='' and {r['name'] for r in window._db_details.values()}=={'006350','006352'}
 assert [window.comboBox_SFM_DB.itemText(i) for i in range(2)]==['006350','006352']
 window.f_DB_assign();assert window.tableWidget_scans.item(0,1).text()=='006350'
 window.checkBox_rearrangeDbAfter.setChecked(True);window.f_DB_assign()
 assert window.tableWidget_scans.item(0,1).text()=='006352'

def test_detector_component_changes_keep_correct_row_and_slits(window,tmp_path):
 pairs=[(0,0),(1,1),(0,0),(1,1),(0,0)]
 p=make_current_nomad(tmp_path/'00044.nxs',pairs=pairs);bind(window,p)
 window.f_SFM_detectorImage_load()
 window.comboBox_SFM_detectorImage_incidentAngle.setCurrentIndex(2)
 window.comboBox_SFM_detectorImage_polarisation.setCurrentText('dd')
 window.f_SFM_detectorImage_draw()
 assert window.comboBox_SFM_detectorImage_incidentAngle.count()==2
 assert window.horizontalSlider_SFM_detectorImage_index.maximum()==1
 assert np.isclose(float(window.lineEdit_SFM_detectorImage_slits_s1hg.text()),np.linspace(.4,.6,5)[3])

def test_bad_flipper_state_uses_explicit_legacy_fallback(window,tmp_path,monkeypatch):
 p=make_current_nomad(tmp_path/'00045.nxs')
 with h5py.File(p,'r+') as f:f['entry0/data_scan/scanned_variables/data'][8,3]=2
 calls=[]
 def choose(path,info):
  calls.append(info)
  return dict(mode='none',order=['uu'],user_confirmed=True,source='user')
 monkeypatch.setattr(window,'_nomad_unpacking_dialog',choose)
 assert window._configure_nomad_file(str(p),force=True)
 assert calls and 'nonbinary' in calls[0]['detected_reason']

def test_positional_width_fallback_and_virtualslit_compatibility(tmp_path):
 p=make_current_nomad(tmp_path/'00046.nxs')
 with h5py.File(p,'r+') as f:
  g=f['entry0/data_scan/scanned_variables/variables_names'];a=g['name'][...]
  a[2:4]=[b'unknown',b'unknown'];del g['name'];g['name']=a
 with h5py.File(p) as f:
  r=m.H5Resolver(f['entry0']);assert np.allclose(m._nomad_slit_source(r,2)[0],np.linspace(.05,.4,8))
 p2=make_nomad(tmp_path/'00047.nxs')
 with h5py.File(p2) as f:
  r=m.H5Resolver(f['entry0']);width,source=m._nomad_slit_source(r,2)
  assert np.allclose(width,1) and source['kind']=='VirtualSlit_fallback'

def test_workspace_settings_do_not_overlap_at_small_window_sizes(window,app):
 window.show();app.processEvents()
 middle=window.tabWidget_reductions.parentWidget()
 for shape in range(3):
  window.comboBox_sampleShape.setCurrentIndex(shape)
  for width,height in [(1180,701),(700,450)]:
   window.resize(width,height);app.processEvents()
   rects=[middle.layout().itemAt(i).geometry() for i in range(middle.layout().count())]
   assert all(a.bottom()<b.top() for a,b in zip(rects,rects[1:]))


@pytest.mark.parametrize('mode',['Pixel vs. Point','Alpha_i vs. Alpha_f','Qx vs. Qz'])
@pytest.mark.parametrize('flip',[False,True])
def test_mesh_coordinates_and_real_cell_cursor(window,tmp_path,app,mode,flip):
 p=make_legacy(tmp_path/'00060.h5');bind(window,p)
 window.f_SFM_reflectivityPreview_load()
 with m.QtCore.QSignalBlocker(window.comboBox_SFM_2Dmap_axes):window.comboBox_SFM_2Dmap_axes.setCurrentText(mode)
 with m.QtCore.QSignalBlocker(window.checkBox_SFM_2Dmap_flip):window.checkBox_SFM_2Dmap_flip.setChecked(flip)
 with m.QtCore.QSignalBlocker(window.comboBox_SFM_2Dmap_lowerNumberOfPointsBy):window.comboBox_SFM_2Dmap_lowerNumberOfPointsBy.setCurrentText('1')
 window.comboBox_2D_renderer.setCurrentIndex(1);window.f_SFM_2Dmap_draw();app.processEvents()
 assert window._mesh_state is not None,window.statusbar.currentMessage()
 g=window._mesh_state['geometry'];assert g['x'].shape==(10,65) and g['values'].shape==(9,64)
 flat=window._mesh_state['indices'][len(window._mesh_state['indices'])//2];i,j=divmod(flat,64)
 x=g['quad_x'][i,j].mean();y=g['quad_y'][i,j].mean();value=window._mesh_value_at(x,y)
 assert value is not None and value['row']==i and value['left']==j
 assert np.isclose(value['value'],g['values'][i,j])
 assert np.array_equal(window._sfm_results[0]['projection'],window._sfm_results[0]['core']['count_image'])

@pytest.mark.parametrize('mode',['Pixel vs. Point','Alpha_i vs. Alpha_f','Qx vs. Qz'])
def test_background_roi_visible_in_existing_and_mesh_views(window,tmp_path,mode):
 p=make_legacy(tmp_path/'00061.h5');bind(window,p)
 window.f_SFM_reflectivityPreview_load()
 assert not window.checkBox_2D_background_roi.isChecked();window.checkBox_2D_background_roi.setChecked(True)
 with m.QtCore.QSignalBlocker(window.comboBox_SFM_2Dmap_axes):window.comboBox_SFM_2Dmap_axes.setCurrentText(mode)
 window.f_SFM_2Dmap_draw();assert any(name.startswith('Background ROI') for name,item in window._map_roi_items)
 window.comboBox_2D_renderer.setCurrentIndex(1);window.f_SFM_2Dmap_draw()
 assert window._mesh_state is not None,window.statusbar.currentMessage()
 assert any('Background ROI' in text.get_text() for text in window._mesh_state['axes'].get_legend().get_texts())

def test_mesh_masked_cells_and_bin_averaging_do_not_change_exports(window,tmp_path):
 p=make_legacy(tmp_path/'00062.h5');bind(window,p)
 window.lineEdit_instrument_sampleCurvature.setText('.2');window.f_SFM_reflectivityPreview_load()
 original=window._sfm_results[0]['y'].copy();window.comboBox_2D_renderer.setCurrentIndex(1)
 with m.QtCore.QSignalBlocker(window.comboBox_SFM_2Dmap_lowerNumberOfPointsBy):window.comboBox_SFM_2Dmap_lowerNumberOfPointsBy.setCurrentText('2')
 window.f_SFM_2Dmap_draw();g=window._mesh_state['geometry']
 r=window._sfm_results[0]
 assert g['values'].shape==(9,32)
 assert np.allclose(g['values'][:,14],r['core']['count_image'][:,28:30].mean(axis=1),equal_nan=True)
 assert np.any(~g['support'])
 window.lineEdit_saveAt.setText(str(tmp_path/'map'));window.f_SFM_2Dmap_export()
 data=np.loadtxt(next((tmp_path/'map').glob('*_2D.dat')))
 assert len(data)==np.isfinite(r['core']['count_image']).sum()
 assert np.allclose(original,r['y'],equal_nan=True)

def test_gap_cap_leaves_blank_mesh_rows_and_cursor_does_not_guess(window,tmp_path):
 p=make_legacy(tmp_path/'00063.h5');bind(window,p);window.f_SFM_reflectivityPreview_load()
 r=window._sfm_results[0].copy();r['theta']=np.array([.1,.2,.3,.4,2.,2.1,2.2,2.3,2.4]);r['tth']=2*r['theta']
 settings=window._read_reduction_settings(True)
 g=m._mesh_geometry(r,settings,'Alpha_i vs. Alpha_f',max_width=.15)
 assert np.any(g['rows']==-1) and np.all(np.isnan(g['values'][g['rows']==-1]))
 assert not g['support'][g['rows']==-1].any()
 with pytest.raises(ValueError):m._mesh_geometry(dict(r,theta=np.ones(9)),settings,'Alpha_i vs. Alpha_f')

def test_mesh_log_limits_and_zero_counts_are_display_only(window,tmp_path):
 p=make_legacy(tmp_path/'00064.h5');bind(window,p);window.f_SFM_reflectivityPreview_load()
 before=window._sfm_results[0]['y'].copy();window.comboBox_2D_renderer.setCurrentIndex(1)
 window.lineEdit_2D_vmin.setText('-1');window.f_SFM_2Dmap_draw()
 assert window._mesh_state is None and window._sfm_valid
 assert np.array_equal(before,window._sfm_results[0]['y'])
 window._mesh_auto_colours();assert window._mesh_state is not None

@pytest.mark.parametrize('fmt',['txt','json'])
@pytest.mark.parametrize('normalization',['none','time','Monitor1','Monitor2'])
def test_complete_summary_roundtrip_fresh_window(window,tmp_path,fmt,normalization):
 p=make_current_nomad(tmp_path/'00065.nxs');bind(window,p)
 with m.QtCore.QSignalBlocker(window.checkBox_reductions_divideByMonitorOrTime):window.checkBox_reductions_divideByMonitorOrTime.setChecked(normalization!='none')
 with m.QtCore.QSignalBlocker(window.comboBox_reductions_divideByMonitorOrTime):window.comboBox_reductions_divideByMonitorOrTime.setCurrentText('time' if normalization=='time' else 'monitor')
 with m.QtCore.QSignalBlocker(window.comboBox_reductions_monitorChannel):window.comboBox_reductions_monitorChannel.setCurrentIndex(1 if normalization=='Monitor2' else 0)
 with m.QtCore.QSignalBlocker(window.checkBox_reductions_subtractBkg):window.checkBox_reductions_subtractBkg.setChecked(True)
 with m.QtCore.QSignalBlocker(window.checkBox_reductions_overilluminationCorr):window.checkBox_reductions_overilluminationCorr.setChecked(True)
 window.lineEdit_instrument_sampleCurvature.setText('-.1');window.lineEdit_sampleLen.setText('80')
 with m.QtCore.QSignalBlocker(window.comboBox_sampleShape):window.comboBox_sampleShape.setCurrentText('Disk / Ellipse')
 window.lineEdit_saveAt.setText(str(tmp_path/'original'));window.f_button_reduceSFM()
 assert not window.statusbar.currentMessage().startswith('Error'),window.statusbar.currentMessage()
 original=window._sfm_results[0];summary=next((tmp_path/'original').glob('*_summary.txt'))
 if fmt!='txt':
  payload=m._read_reduction_recipe(summary);summary=summary.with_suffix('.json');summary.write_text(json.dumps(payload))
 recipe=m._read_reduction_recipe(str(summary));assert recipe['engine']==m._SUMMARY_ENGINE
 clone=m.GUI()
 try:
  clone.lineEdit_instrument_wavelength.setText('9.5');results=clone.load_reduction_summary(str(p),str(summary));r=results[0]
  assert r['metadata']['reproduction']['verified']
  assert np.allclose(r['y'],original['y'],equal_nan=True) and np.allclose(r['covariance'],original['covariance'])
  assert np.array_equal(r['mask'],original['mask']) and np.array_equal(r['raw_frame_indices'],original['raw_frame_indices'])
  assert clone._read_reduction_settings(True)['width_convention']=='sigma'
  assert clone.lineEdit_saveAt.text().endswith('reproduced')
  clone.f_button_reduceSFM();assert not clone.statusbar.currentMessage().startswith('Error'),clone.statusbar.currentMessage()
 finally:dispose_window(clone)

def test_four_state_summary_includes_saved_reference_statistics(window,tmp_path):
 pairs=[(1,1),(1,0),(0,1),(0,0)]*4
 sample=make_current_nomad(tmp_path/'00067.nxs',pairs=pairs);reference=make_current_nomad(tmp_path/'00066.nxs',pairs=pairs)
 bind(window,sample);add_direct_beam(window,reference)
 window.checkBox_reductions_divideByMonitorOrTime.setChecked(True)
 window.comboBox_reductions_monitorChannel.setCurrentIndex(1)
 window.lineEdit_saveAt.setText(str(tmp_path/'source'));window.f_button_reduceSFM()
 assert not window.statusbar.currentMessage().startswith('Error'),window.statusbar.currentMessage()
 summary=next((tmp_path/'source').glob('*_summary.txt'));expected={r['pol']:r['y'].copy() for r in window._sfm_results}
 reference.unlink();clone=m.GUI()
 try:
  results=clone.load_reduction_summary(str(sample),str(summary))
  assert len(results)==4
  for r in results:assert r['metadata']['reproduction']['verified'] and np.allclose(r['y'],expected[r['pol']])
  clone.f_button_reduceSFM();assert not clone.statusbar.currentMessage().startswith('Error'),clone.statusbar.currentMessage()
  clone.comboBox_reductions_monitorChannel.setCurrentIndex(0)
  assert not clone._sfm_valid and 'different exposure' in clone.statusbar.currentMessage()
 finally:dispose_window(clone)

def test_reduce_all_notice_and_batch_summary_reproduce_actual_zero_curvature(window,tmp_path,monkeypatch):
 p=make_legacy(tmp_path/'00068.h5');bind(window,p);window.lineEdit_instrument_sampleCurvature.setText('.25');window.lineEdit_saveAt.setText(str(tmp_path/'batch'))
 notices=[];monkeypatch.setattr(m.QtWidgets.QMessageBox,'information',lambda *a,**k:notices.append(a[2]))
 window.f_button_reduceAll();assert notices and 'zero curvature' in notices[0]
 summary=next((tmp_path/'batch').glob('*_summary.txt'));recipe=m._read_reduction_recipe(str(summary));assert recipe['channels'][0]['settings']['curvature']==0
 clone=m.GUI()
 try:assert clone.load_reduction_summary(str(p),str(summary))[0]['metadata']['reproduction']['verified']
 finally:dispose_window(clone)
 notices.clear();window.lineEdit_instrument_sampleCurvature.setText('0');window.f_button_reduceAll();assert not notices

def test_bad_raw_identity_version_or_recipe_does_not_change_settings(window,tmp_path):
 p=make_legacy(tmp_path/'00069.h5');bind(window,p);window.lineEdit_saveAt.setText(str(tmp_path/'good'));window.f_button_reduceSFM()
 summary=next((tmp_path/'good').glob('*_summary.txt'));recipe=(m._read_aggregate_recipe(summary) or m._read_reduction_recipe(summary));before=window._read_reduction_settings(True)
 wrong=make_legacy(tmp_path/'00070.h5')
 with h5py.File(wrong,'r+') as f:f['S00001/instrument/detectors/psd/data'][0,0,0]=99
 with pytest.raises(ValueError,match='SHA256'):window.load_reduction_summary(str(wrong),str(summary))
 assert window._read_reduction_settings(True)==before
 bad=tmp_path/'bad.json';recipe['engine']='incompatible';recipe['recipe_sha256']=m._recipe_checksum(recipe);bad.write_text(json.dumps(recipe))
 with pytest.raises(ValueError,match='incompatible'):window.load_reduction_summary(str(p),str(bad))
 assert window._read_reduction_settings(True)==before
 bad.write_text('[]')
 with pytest.raises(ValueError,match='JSON object'):m._read_reduction_recipe(str(bad))

def test_numerical_reproduction_failure_rolls_back_ui(window,tmp_path):
 p=make_legacy(tmp_path/'00071.h5');bind(window,p);window.lineEdit_saveAt.setText(str(tmp_path/'good'));window.f_button_reduceSFM()
 original=window._read_reduction_settings(True)
 summary=next((tmp_path/'good').glob('*_summary.txt'));recipe=(m._read_aggregate_recipe(summary) or m._read_reduction_recipe(summary))
 recipe['channels'][0]['expected']['data']='0'*64;recipe['recipe_sha256']=m._recipe_checksum(recipe)
 bad=tmp_path/'wrong_values.json';bad.write_text(json.dumps(recipe))
 with pytest.raises(ValueError,match='verification failed'):window.load_reduction_summary(str(p),str(bad))
 assert window._read_reduction_settings(True)==original and window._sfm_valid

def test_changed_restored_settings_are_marked_as_new_reduction(window,tmp_path):
 p=make_legacy(tmp_path/'00072.h5');bind(window,p);window.lineEdit_saveAt.setText(str(tmp_path/'orig'));window.f_button_reduceSFM()
 summary=next((tmp_path/'orig').glob('*_summary.txt'));window.load_reduction_summary(str(p),str(summary))
 window.lineEdit_instrument_offsetFull.setText('.01');window.f_SFM_reflectivityPreview_load()
 assert window._sfm_valid and not window._sfm_results[0]['metadata']['reproduction']['verified']

def test_legacy_metadata_can_be_authenticated_and_replayed(window,tmp_path):
 p=make_legacy(tmp_path/'00073.h5');bind(window,p);window.lineEdit_saveAt.setText(str(tmp_path/'old'));window.f_button_reduceSFM()
 metadata=tmp_path/'old'/'legacy.metadata.json';data=window._sfm_results[0]['export_metadata'].copy();data['version']='1.3.0';metadata.write_text(json.dumps(data))
 clone=m.GUI()
 try:assert clone.load_reduction_summary(str(p),str(metadata))[0]['metadata']['reproduction']['verified']
 finally:dispose_window(clone)
 oldtxt=tmp_path/'old_summary.txt';oldtxt.write_text('pySAred quantitative reduction\nSettings: {}')
 with pytest.raises(ValueError,match='complete importable recipe'):m._read_reduction_recipe(str(oldtxt))

def test_load_summary_button_and_map_view_restoration(window,tmp_path,monkeypatch):
 p=make_legacy(tmp_path/'00074.h5');bind(window,p);window.lineEdit_saveAt.setText(str(tmp_path/'orig'))
 window.comboBox_2D_renderer.setCurrentIndex(1);window.comboBox_2D_colormap.setCurrentText('magma')
 window.f_button_reduceSFM();summary=next((tmp_path/'orig').glob('*_summary.txt'))
 clone=m.GUI();paths=iter([(str(summary),''),(str(p),'')])
 monkeypatch.setattr(m.QtWidgets.QFileDialog,'getOpenFileName',lambda *a,**k:next(paths))
 try:
  clone.pushButton_importSummary.click()
  assert clone._sfm_valid and clone.comboBox_2D_renderer.currentIndex()==1 and clone.comboBox_2D_colormap.currentText()=='magma'
 finally:dispose_window(clone)


def test_mesh_coordinate_formula_with_calibrated_offsets(window,tmp_path):
 p=make_legacy(tmp_path/'00075.h5');bind(window,p);window.f_SFM_reflectivityPreview_load()
 r=window._sfm_results[0];s=dict(window._read_reduction_settings(True),_detector_columns=64,detector_active_width_mm=320,detector_distance=2400,detector_2theta_offset_deg=.015)
 ai,af=m._map_coordinates([.4],[.9],[31,32],s,31.5,False,'Alpha_i vs. Alpha_f')
 delta=-np.rad2deg(np.arctan(np.array([-.5,.5])*5/2400))
 assert np.allclose(ai,.4) and np.allclose(af,.9-.015-.4+delta)
 qx,qz=m._map_coordinates([.4],[.9],[31,32],s,31.5,False,'Qx vs. Qz')
 assert np.allclose(qx,2*np.pi/s['wavelength']*(np.cos(np.deg2rad(af))-np.cos(np.deg2rad(ai))))
 assert np.allclose(qz,2*np.pi/s['wavelength']*(np.sin(np.deg2rad(af))+np.sin(np.deg2rad(ai))))


def test_descending_mesh_cap_and_folded_q_cells(window,tmp_path):
 p=make_legacy(tmp_path/'00076.h5');bind(window,p);window.f_SFM_reflectivityPreview_load()
 r=window._sfm_results[0];s=window._read_reduction_settings(True)
 g=m._mesh_geometry(dict(r,theta=r['theta'][::-1],tth=r['tth'][::-1]),s,'Alpha_i vs. Alpha_f',max_width=.05)
 assert np.all(np.diff(g['theta_edges'])<0) and np.count_nonzero(g['rows']==-1)==8
 q=m._mesh_geometry(r,s,'Qx vs. Qz')
 assert np.any(~q['support']) and np.any(q['support'])
 assert not q['support'][0,32]  # crosses the Q fold, ai+af=0


def test_mesh_cursor_handles_large_cells_and_blank_gap(window,tmp_path,app):
 p=make_legacy(tmp_path/'00077.h5');bind(window,p);window.f_SFM_reflectivityPreview_load()
 with m.QtCore.QSignalBlocker(window.comboBox_SFM_2Dmap_lowerNumberOfPointsBy):window.comboBox_SFM_2Dmap_lowerNumberOfPointsBy.setCurrentText('1')
 window.comboBox_2D_renderer.setCurrentIndex(1);window.f_SFM_2Dmap_draw()
 g=window._mesh_state['geometry']
 # Force nearest-centre misses to exercise the exact bounding-box fallback.
 class Tree:
  def query(self,*a,**k):return 0,np.arange(16)
 window._mesh_state['tree']=Tree()
 assert window._mesh_value_at(50.5,7.5)['left']==50
 assert window._mesh_value_at(-5,7.5) is None
 with m.QtCore.QSignalBlocker(window.comboBox_SFM_2Dmap_axes):window.comboBox_SFM_2Dmap_axes.setCurrentText('Alpha_i vs. Alpha_f')
 window.lineEdit_2D_gap.setText('.05');window.f_SFM_2Dmap_draw();g=window._mesh_state['geometry']
 i=int(np.flatnonzero(g['rows']==-1)[0]);j=31
 assert window._mesh_value_at(g['quad_x'][i,j].mean(),g['quad_y'][i,j].mean()) is None


@pytest.mark.parametrize('convention,coordinate',[('FWHM','Radians'),('sigma','Degrees')])
def test_summary_restores_scale_recorded_slits_and_filters(window,tmp_path,convention,coordinate):
 p=make_legacy(tmp_path/'00078.h5');bind(window,p)
 for w,val in [(window.lineEdit_instrument_s1Override,'.6'),(window.lineEdit_instrument_s2Override,'.3'),(window.lineEdit_reductions_scaleFactor,'123'),(window.lineEdit_instrument_offsetFull,'.012'),(window.lineEdit_SFM_reflectivityPreview_skipPoints_left,'2'),(window.lineEdit_SFM_reflectivityPreview_skipPoints_right,'1')]:
  with m.QtCore.QSignalBlocker(w):w.setText(val)
 with m.QtCore.QSignalBlocker(window.checkBox_reductions_scaleFactor):window.checkBox_reductions_scaleFactor.setChecked(True)
 with m.QtCore.QSignalBlocker(window.comboBox_export_angle):window.comboBox_export_angle.setCurrentText(coordinate)
 with m.QtCore.QSignalBlocker(window.comboBox_export_resolutionConvention):window.comboBox_export_resolutionConvention.setCurrentIndex(window.comboBox_export_resolutionConvention.findData(convention))
 window.lineEdit_saveAt.setText(str(tmp_path/'original'));window.f_button_reduceSFM();assert window._sfm_valid
 summary=next((tmp_path/'original').glob('*_summary.txt'));clone=m.GUI()
 try:
  r=clone.load_reduction_summary(str(p),str(summary))[0];assert r['metadata']['reproduction']['verified']
  assert r['metadata']['settings']['scale']==123 and r['metadata']['settings']['s1_override'] is None
  assert r['metadata']['settings']['width_convention']==convention and r['metadata']['settings']['coordinate']==coordinate
 finally:dispose_window(clone)


def test_summary_preserved_after_write_failure(window,tmp_path,monkeypatch):
 p=make_legacy(tmp_path/'00079.h5');bind(window,p);window.lineEdit_saveAt.setText(str(tmp_path/'orig'));window.f_button_reduceSFM()
 summary=next((tmp_path/'orig').glob('*_summary.txt'));assert not list((tmp_path/'orig').glob('*.json'))
 before=[summary.read_bytes()];original=m.os.replace
 def replace(a,b):
  if Path(b)==summary and Path(a).name.startswith('.pysared_recipe_') and 'backup' not in Path(a).name:raise OSError('simulated summary write failure')
  return original(a,b)
 monkeypatch.setattr(m.os,'replace',replace)
 with pytest.raises(OSError):window._write_quantitative_summary(str(summary),window._sfm_results,['test.dat'])
 assert [summary.read_bytes()]==before
 assert not list((tmp_path/'orig').glob('.pysared_recipe*'))


def test_cancelled_summary_import_leaves_state_unchanged(window,monkeypatch):
 before=window._read_reduction_settings(True)
 monkeypatch.setattr(m.QtWidgets.QFileDialog,'getOpenFileName',lambda *a,**k:('',''))
 window.f_load_reduction_summary();assert window._read_reduction_settings(True)==before


def test_one_point_pixel_mesh_and_legacy_view_remain_available(window,tmp_path):
 p=make_legacy(tmp_path/'00080.h5',n=1);bind(window,p)
 with m.QtCore.QSignalBlocker(window.checkBox_export_skipFirst):window.checkBox_export_skipFirst.setChecked(False)
 window.f_SFM_reflectivityPreview_load();window.f_SFM_2Dmap_draw();assert window._sfm_valid and window._sfm_map_last is not None
 window.comboBox_2D_renderer.setCurrentIndex(1);window.f_SFM_2Dmap_draw();assert window._mesh_state is not None
 with m.QtCore.QSignalBlocker(window.comboBox_SFM_2Dmap_axes):window.comboBox_SFM_2Dmap_axes.setCurrentText('Alpha_i vs. Alpha_f')
 window.f_SFM_2Dmap_draw();assert window._mesh_state is None and window._sfm_valid
 assert 'At least two' in window.statusbar.currentMessage()
